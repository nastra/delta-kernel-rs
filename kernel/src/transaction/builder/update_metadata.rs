//! Protocol and metadata preparation for updates to an existing table. See
//! [`prepare_update_table_metadata`].

use std::collections::HashMap;
use std::sync::Arc;

use super::metadata_validation::{is_property_true, validate_metadata_for_write};
use crate::actions::Metadata;
use crate::expressions::ColumnName;
use crate::schema::{DataType, SchemaRef, StructType};
use crate::table_configuration::TableConfiguration;
use crate::table_features::{
    ColumnMappingMode, TableFeature, add_feature_to_lists, add_schema_required_features,
    assign_column_mapping_to_existing_fields, assign_iceberg_compat_nested_ids,
    check_no_deletion_vectors_support, ensure_domain_metadata_dependency,
    get_column_mapping_mode_from_properties, physical_to_logical_column_name_and_type,
};
use crate::table_properties::{
    ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3, ENABLE_ROW_TRACKING,
};
use crate::utils::require;
use crate::{KernelError, KernelResult, Result};

/// Table configuration that an update to an existing table commits.
#[derive(Debug)]
pub(super) struct PreparedUpdateTableMetadata {
    pub(super) table_config: TableConfiguration,
    /// `true` if the protocol differs from the read snapshot's protocol.
    pub(super) should_emit_protocol: bool,
}

/// Derives and validates the table configuration for `requested`, the metadata an update commits.
///
/// `requested` is the read snapshot's metadata with the schema and property changes of the update
/// applied. The result retains every protocol feature of `read_config` and adds the features that
/// the data types and annotations of the final schema require (see
/// [`add_schema_required_features`]), plus `columnMapping` when name mode is enabled. Non-null
/// fields do not add `invariants`. The protocol changes only when a feature is added.
///
/// Supported transitions from `read_config`:
/// - The column mapping mode may only change from `none` to `name`, and not together with a schema
///   change. Enabling `name` assigns ids to the existing fields and uses their current names as
///   physical names, since the existing data files were written with those names.
/// - Row tracking and `icebergCompatV3` cannot be enabled or disabled.
/// - When column mapping and IcebergCompat V2 or V3 are enabled, array and map slots without
///   `delta.columnMapping.nested.ids` are assigned ids.
///
/// The final configuration must pass the write-time checks CREATE TABLE also runs (Kernel write
/// support, IcebergCompat, UniForm, and row-tracking column names), and an `icebergCompatV2` table
/// must not support `deletionVectors`. With schema changes, the clustering columns
/// (`physical_clustering_columns`, by physical name) and `delta.dataSkippingStatsColumns` must
/// still resolve to the same fields.
pub(super) fn prepare_update_table_metadata(
    read_config: &TableConfiguration,
    requested: Metadata,
    has_schema_changes: bool,
    physical_clustering_columns: Option<&[ColumnName]>,
) -> Result<PreparedUpdateTableMetadata> {
    let mut configuration = requested.configuration().clone();
    validate_transitions(read_config, &configuration, has_schema_changes)?;

    let original_schema: SchemaRef = Arc::new(requested.parse_schema()?);
    let mut schema = original_schema.clone();
    let new_mode = get_column_mapping_mode_from_properties(&configuration)?;
    let enables_column_mapping =
        get_column_mapping_mode_from_properties(read_config.metadata().configuration())?
            != new_mode;
    if enables_column_mapping {
        schema = assign_column_mapping_to_existing_fields(&schema, &mut configuration)?;
    }
    if new_mode != ColumnMappingMode::None && is_iceberg_compat_enabled(&configuration) {
        schema = assign_iceberg_compat_nested_ids(&schema, &mut configuration)?;
    }
    let requested = if Arc::ptr_eq(&schema, &original_schema) {
        requested
    } else {
        requested.with_schema(schema.clone())?
    };

    let mut reader_features = Vec::new();
    let mut writer_features = Vec::new();
    if enables_column_mapping {
        add_feature_to_lists(
            TableFeature::ColumnMapping,
            &mut reader_features,
            &mut writer_features,
        );
    }
    add_schema_required_features(&schema, &mut reader_features, &mut writer_features);
    ensure_domain_metadata_dependency(&mut reader_features, &mut writer_features);
    // Either form of a preview/stable feature satisfies a derived feature: adding the stable form
    // next to a supported preview could break clients that only understand the preview, and adding
    // the preview next to a supported stable form would upgrade the protocol on every update.
    reader_features.retain(|feature| !read_config.is_feature_supported_in_any_form(feature));
    writer_features.retain(|feature| !read_config.is_feature_supported_in_any_form(feature));
    let should_emit_protocol = !writer_features.is_empty();
    let metadata = requested.with_configuration(configuration);
    let table_config = if should_emit_protocol {
        let protocol =
            read_config.protocol_with_features_added(reader_features, writer_features)?;
        TableConfiguration::try_new_from(
            read_config,
            Some(metadata),
            Some(protocol),
            read_config.version(),
        )?
    } else {
        TableConfiguration::try_new_with_schema(read_config, metadata, schema)?
    };
    validate_final_configuration(&table_config)?;
    if has_schema_changes {
        validate_references_retained(read_config, &table_config, physical_clustering_columns)?;
    }
    Ok(PreparedUpdateTableMetadata {
        table_config,
        should_emit_protocol,
    })
}

fn is_iceberg_compat_enabled(configuration: &HashMap<String, String>) -> bool {
    [ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3]
        .iter()
        .any(|key| is_property_true(configuration, key))
}

/// Rejects configuration transitions that Kernel does not support on existing tables.
fn validate_transitions(
    read_config: &TableConfiguration,
    new_configuration: &HashMap<String, String>,
    has_schema_changes: bool,
) -> KernelResult<()> {
    let old_configuration = read_config.metadata().configuration();
    let old_mode = get_column_mapping_mode_from_properties(old_configuration)?;
    let new_mode = get_column_mapping_mode_from_properties(new_configuration)?;
    if old_mode != new_mode {
        if (old_mode, new_mode) != (ColumnMappingMode::None, ColumnMappingMode::Name) {
            return Err(KernelError::unsupported(format!(
                "Changing column mapping mode from '{old_mode}' to '{new_mode}' is not supported"
            )));
        }
        if has_schema_changes {
            return Err(KernelError::unsupported(
                "Cannot update mapping mode and perform schema evolution",
            ));
        }
    }
    // Enabling requires backfilling row ids and row commit versions, and disabling cannot be
    // undone.
    if is_property_true(old_configuration, ENABLE_ROW_TRACKING)
        != is_property_true(new_configuration, ENABLE_ROW_TRACKING)
    {
        return Err(KernelError::unsupported(
            "Row tracking support cannot be changed once the table is created.",
        ));
    }
    match (
        is_property_true(old_configuration, ENABLE_ICEBERG_COMPAT_V3),
        is_property_true(new_configuration, ENABLE_ICEBERG_COMPAT_V3),
    ) {
        (false, true) => Err(KernelError::unsupported(format!(
            "Cannot enable {ENABLE_ICEBERG_COMPAT_V3} on an existing table. Enablement is only \
             supported upon table creation."
        ))),
        (true, false) => Err(KernelError::unsupported(format!(
            "Disabling {ENABLE_ICEBERG_COMPAT_V3} on an existing table is not allowed."
        ))),
        _ => Ok(()),
    }
}

/// Validates the configuration an update commits: the checks CREATE TABLE also runs, plus the
/// rejection of `deletionVectors` support on `icebergCompatV2` tables.
fn validate_final_configuration(table_config: &TableConfiguration) -> Result<()> {
    validate_metadata_for_write(table_config)?;
    // Not part of `validate_metadata_for_write`: CREATE TABLE still accepts inactive deletion
    // vectors (#3225). The final protocol retains every read-protocol feature, so this also
    // rejects deletion vectors that only the read protocol supports.
    check_no_deletion_vectors_support(table_config)?;
    Ok(())
}

/// Rejects a schema change after which a column reference of the final table configuration no
/// longer resolves to the same field.
///
/// `physical_clustering_columns` are the clustering columns in effect after the transaction, by
/// physical name. Renaming a clustering column keeps its physical name and therefore its
/// clustering reference; dropping it would leave a dangling reference.
/// `delta.dataSkippingStatsColumns` names columns by logical path, so its entries must not be
/// dropped or renamed. Partition columns are checked earlier, by `evolve_metadata_to_schema`.
fn validate_references_retained(
    read_config: &TableConfiguration,
    final_config: &TableConfiguration,
    physical_clustering_columns: Option<&[ColumnName]>,
) -> KernelResult<()> {
    if let Some(columns) = physical_clustering_columns {
        validate_clustering_columns_retained(read_config, final_config, columns)?;
    }
    if let Some(columns) = &final_config.table_properties().data_skipping_stats_columns {
        validate_stats_columns_unchanged(
            columns,
            &read_config.logical_schema(),
            &final_config.logical_schema(),
        )?;
    }
    Ok(())
}

/// Rejects an updated table configuration whose schema no longer contains every clustering column.
fn validate_clustering_columns_retained(
    read_config: &TableConfiguration,
    updated_config: &TableConfiguration,
    physical_clustering_columns: &[ColumnName],
) -> KernelResult<()> {
    let column_mapping_mode = updated_config.column_mapping_mode();
    let updated_schema = updated_config.logical_schema();
    for column in physical_clustering_columns {
        if physical_to_logical_column_name_and_type(&updated_schema, column, column_mapping_mode)
            .is_err()
        {
            let logical_name = physical_to_logical_column_name_and_type(
                &read_config.logical_schema(),
                column,
                read_config.column_mapping_mode(),
            )
            .map_or_else(|_| column.clone(), |(name, _)| name);
            return Err(KernelError::schema(format!(
                "Cannot drop clustering column '{logical_name}'"
            )));
        }
    }
    Ok(())
}

/// Rejects dropping or renaming a column listed in `delta.dataSkippingStatsColumns`.
///
/// Kernel's stats collection resolves entries by exact name, while Delta Spark resolves them
/// case-insensitively. An entry protects every column it resolves to either way, so neither
/// engine loses the stats column or is left with an entry that names no column.
fn validate_stats_columns_unchanged(
    columns: &[ColumnName],
    current_schema: &StructType,
    schema: &StructType,
) -> KernelResult<()> {
    for column in columns {
        for exact in [true, false] {
            let Some(ids) = column_mapping_ids_at_path(current_schema, column, exact) else {
                continue;
            };
            require!(
                column_mapping_ids_at_path(schema, column, exact).as_ref() == Some(&ids),
                KernelError::schema(format!(
                    "Cannot drop or rename column '{column}': it is listed in \
                     delta.dataSkippingStatsColumns"
                ))
            );
        }
    }
    Ok(())
}

/// Returns the column-mapping IDs of the struct fields along `path`, or `None` if the path does
/// not resolve. Names match exactly if `exact` is set, and case-insensitively otherwise.
fn column_mapping_ids_at_path(
    schema: &StructType,
    path: &ColumnName,
    exact: bool,
) -> Option<Vec<i64>> {
    let mut ids = Vec::new();
    let mut current = Some(schema);
    for segment in path.path() {
        let fields = current?;
        let field = if exact {
            fields.field(segment)?
        } else {
            fields
                .fields()
                .find(|field| field.name().eq_ignore_ascii_case(segment))?
        };
        ids.push(field.column_mapping_id()?);
        current = match field.data_type() {
            DataType::Struct(struct_type) => Some(struct_type),
            _ => None,
        };
    }
    Some(ids)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use rstest::rstest;
    use strum::IntoEnumIterator as _;
    use test_utils::assert_result_error_with_message;

    use super::*;
    use crate::actions::Protocol;
    use crate::committer::FileSystemCommitter;
    use crate::engine::sync::SyncEngine;
    use crate::object_store::memory::InMemory;
    use crate::schema::{
        ArrayType, ColumnMetadataKey, DataType, MapType, MetadataValue, StructField, StructType,
        schema_ref,
    };
    use crate::table_features::{
        TABLE_FEATURES_MIN_READER_VERSION, TABLE_FEATURES_MIN_WRITER_VERSION,
    };
    use crate::table_properties::{
        COLUMN_MAPPING_MAX_COLUMN_ID, COLUMN_MAPPING_MODE, ENABLE_DELETION_VECTORS,
        ENABLE_IN_COMMIT_TIMESTAMPS, IN_COMMIT_TIMESTAMP_ENABLEMENT_TIMESTAMP,
        IN_COMMIT_TIMESTAMP_ENABLEMENT_VERSION, MATERIALIZED_ROW_COMMIT_VERSION_COLUMN_NAME,
        MATERIALIZED_ROW_ID_COLUMN_NAME, UNIVERSAL_FORMAT_ENABLED_FORMATS,
    };
    use crate::transaction::create_table::create_table;
    use crate::transaction::schema_evolution::{SchemaOperation, evolve_metadata};
    use crate::transforms::{SchemaTransform, transform_output_type};
    use crate::unit_test_utils::{load_test_table, test_schema_flat};

    fn create_test_table(schema: SchemaRef, properties: &[(&str, &str)]) -> TableConfiguration {
        let engine = SyncEngine::new_with_store(Arc::new(InMemory::new()));
        create_table("memory:///", schema, "test", true)
            .with_table_properties(properties.iter().copied())
            .build(&engine, Box::new(FileSystemCommitter::new()))
            .unwrap()
            .commit(&engine)
            .unwrap()
            .unwrap_post_commit_snapshot()
            .table_configuration()
            .clone()
    }

    fn add_column(
        read_config: &TableConfiguration,
        field: StructField,
    ) -> Result<PreparedUpdateTableMetadata> {
        let metadata =
            evolve_metadata(read_config, vec![SchemaOperation::add_column(None, field)])?;
        prepare_update_table_metadata(read_config, metadata, true, None)
    }

    /// Returns the read metadata with `changes` applied: `Some` sets a key, `None` removes it.
    fn with_configuration(
        read_config: &TableConfiguration,
        changes: &[(&str, Option<&str>)],
    ) -> Metadata {
        let mut configuration = read_config.metadata().configuration().clone();
        for (key, value) in changes {
            match value {
                Some(value) => configuration.insert(key.to_string(), value.to_string()),
                None => configuration.remove(*key),
            };
        }
        read_config
            .metadata()
            .clone()
            .with_configuration(configuration)
    }

    fn nested_ids(config: &TableConfiguration, field: &str) -> Option<MetadataValue> {
        config
            .logical_schema()
            .field(field)
            .unwrap()
            .get_config_value(&ColumnMetadataKey::ColumnMappingNestedIds)
            .cloned()
    }

    #[rstest]
    fn schema_change_derives_type_feature_and_retains_existing_features(
        #[values(
            (DataType::TIMESTAMP_NTZ, TableFeature::TimestampWithoutTimezone),
            (DataType::unshredded_variant(), TableFeature::VariantType),
            (DataType::file_type(), TableFeature::FileTypePreview)
        )]
        added: (DataType, TableFeature),
        #[values("table-without-dv-small", "kernel_created")] table: &str,
    ) {
        assert_schema_change_derives_type_feature_and_retains_existing_features(added, table);
    }

    /// Legacy writer version 5 implies `checkConstraints`, which Kernel writes only with
    /// `check-constraints-in-dev`.
    #[cfg(feature = "check-constraints-in-dev")]
    #[rstest]
    fn schema_change_on_legacy_column_mapping_protocol_retains_existing_features(
        #[values(
            (DataType::TIMESTAMP_NTZ, TableFeature::TimestampWithoutTimezone),
            (DataType::unshredded_variant(), TableFeature::VariantType),
            (DataType::file_type(), TableFeature::FileTypePreview)
        )]
        added: (DataType, TableFeature),
    ) {
        assert_schema_change_derives_type_feature_and_retains_existing_features(
            added,
            "cdf-column-mapping-name-mode",
        );
    }

    #[rstest]
    #[case::writer_only_feature_keeps_legacy_reader(
        1,
        collated_string_field(),
        TableFeature::Collations,
        1,
        None
    )]
    #[case::reader_writer_feature_on_reader_2_writer_2(
        2,
        StructField::nullable("added", DataType::TIMESTAMP_NTZ),
        TableFeature::TimestampWithoutTimezone,
        TABLE_FEATURES_MIN_READER_VERSION,
        Some(vec![TableFeature::TimestampWithoutTimezone])
    )]
    fn schema_change_on_legacy_writer_2_protocol_upgrades_to_writer_7(
        #[case] reader_version: i32,
        #[case] added: StructField,
        #[case] expected_added: TableFeature,
        #[case] expected_reader_version: i32,
        #[case] expected_reader_features: Option<Vec<TableFeature>>,
    ) {
        let (_engine, snapshot, _tempdir) = load_test_table("table-without-dv-small").unwrap();
        let protocol = Protocol::try_new_legacy(reader_version, 2).unwrap();
        let read_config = with_pm(snapshot.table_configuration(), None, Some(protocol));

        let prepared = add_column(&read_config, added).unwrap();

        assert!(prepared.should_emit_protocol);
        let protocol = prepared.table_config.protocol();
        assert_eq!(protocol.min_reader_version(), expected_reader_version);
        assert_eq!(
            protocol.min_writer_version(),
            TABLE_FEATURES_MIN_WRITER_VERSION
        );
        assert_eq!(
            protocol.reader_features(),
            expected_reader_features.as_deref()
        );
        let writer_features = protocol.writer_features().unwrap();
        assert!(
            writer_features.contains(&expected_added),
            "{expected_added} not added"
        );
        assert!(
            expected_added
                .alternate_form()
                .is_none_or(|other| !writer_features.contains(&other))
        );
        for retained in [TableFeature::AppendOnly, TableFeature::Invariants] {
            assert!(
                writer_features.contains(&retained),
                "{retained} was dropped"
            );
        }
        assert!(!writer_features.contains(&TableFeature::ColumnMapping));
    }

    /// Runs under default features, unlike the add-column test on the same reader-2/writer-5
    /// table, which needs `check-constraints-in-dev` to write.
    #[test]
    fn protocol_with_features_added_keeps_supported_implied_legacy_reader_features() {
        let (_engine, snapshot, _tempdir) =
            load_test_table("cdf-column-mapping-name-mode").unwrap();
        let read_config = snapshot.table_configuration();
        assert_eq!(read_config.protocol().min_reader_version(), 2);
        assert!(read_config.is_feature_supported(&TableFeature::ColumnMapping));
        let ntz = TableFeature::TimestampWithoutTimezone;

        let protocol = read_config
            .protocol_with_features_added(vec![ntz.clone()], vec![ntz.clone()])
            .unwrap();

        let mut reader_features = protocol.reader_features().unwrap().to_vec();
        reader_features.sort_by_key(|feature| feature.to_string());
        assert_eq!(reader_features, [TableFeature::ColumnMapping, ntz]);
        assert!(
            protocol
                .writer_features()
                .unwrap()
                .contains(&TableFeature::ColumnMapping)
        );
    }

    #[test]
    fn collated_column_on_preview_collations_table_keeps_protocol() {
        let created = create_test_table(test_schema_flat(), &[]);
        let protocol = created.protocol();
        let mut writer_features = protocol.writer_features().unwrap().to_vec();
        writer_features.extend([
            TableFeature::CollationsPreview,
            TableFeature::DomainMetadata,
        ]);
        let protocol = Protocol::try_new_modern(
            protocol.reader_features().unwrap().to_vec(),
            writer_features,
        )
        .unwrap();
        let read_config = with_pm(&created, None, Some(protocol));

        let prepared = add_column(&read_config, collated_string_field()).unwrap();

        assert!(!prepared.should_emit_protocol);
        assert!(
            !prepared
                .table_config
                .protocol()
                .writer_features()
                .unwrap()
                .contains(&TableFeature::Collations)
        );
    }

    #[test]
    fn protocol_upgrade_lists_writer_only_column_mapping_as_reader_feature() {
        let (_engine, snapshot, _tempdir) = load_test_table("table-without-dv-small").unwrap();
        let loaded = snapshot.table_configuration();
        let protocol = Protocol::try_new_modern(
            Vec::<TableFeature>::new(),
            [TableFeature::AppendOnly, TableFeature::ColumnMapping],
        )
        .unwrap();
        let read_config = with_pm(loaded, None, Some(protocol));

        let prepared = add_column(
            &read_config,
            StructField::nullable("added", DataType::TIMESTAMP_NTZ),
        )
        .unwrap();

        let mut reader_features = prepared
            .table_config
            .protocol()
            .reader_features()
            .unwrap()
            .to_vec();
        reader_features.sort_by_key(|feature| feature.to_string());
        assert_eq!(
            reader_features,
            [
                TableFeature::ColumnMapping,
                TableFeature::TimestampWithoutTimezone
            ]
        );
    }

    /// Returns `config` with its metadata and/or protocol replaced.
    fn with_pm(
        config: &TableConfiguration,
        metadata: Option<Metadata>,
        protocol: Option<Protocol>,
    ) -> TableConfiguration {
        TableConfiguration::try_new_from(config, metadata, protocol, config.version()).unwrap()
    }

    fn collated_string_field() -> StructField {
        StructField::nullable("added", DataType::STRING).with_metadata([(
            ColumnMetadataKey::Collations.as_ref(),
            MetadataValue::Other(serde_json::json!({ "added": "test.ASCII_CI" })),
        )])
    }

    fn assert_schema_change_derives_type_feature_and_retains_existing_features(
        added: (DataType, TableFeature),
        table: &str,
    ) {
        let (data_type, feature) = added;
        let read_config = if table == "kernel_created" {
            create_test_table(
                test_schema_flat(),
                &[
                    (ENABLE_DELETION_VECTORS, "true"),
                    ("delta.appendOnly", "true"),
                ],
            )
        } else {
            let (_engine, snapshot, _tempdir) = load_test_table(table).unwrap();
            snapshot.table_configuration().clone()
        };
        assert!(!read_config.is_feature_supported(&feature));
        let retained: Vec<_> = TableFeature::iter()
            .filter(|feature| read_config.is_feature_supported(feature))
            .collect();
        assert!(!retained.is_empty());

        let prepared = add_column(&read_config, StructField::nullable("added", data_type)).unwrap();

        assert!(prepared.should_emit_protocol);
        let config = &prepared.table_config;
        assert!(config.is_feature_supported(&feature));
        for retained_feature in &retained {
            assert!(
                config.is_feature_supported(retained_feature),
                "{retained_feature} was dropped"
            );
        }
        assert_eq!(
            config.column_mapping_mode(),
            read_config.column_mapping_mode()
        );
    }

    #[test]
    fn schema_change_without_new_feature_keeps_protocol() {
        let read_config = create_test_table(schema_ref! { nullable "ts": TIMESTAMP_NTZ }, &[]);
        let prepared = add_column(
            &read_config,
            StructField::nullable("ts2", DataType::TIMESTAMP_NTZ),
        )
        .unwrap();
        assert!(!prepared.should_emit_protocol);
        assert_eq!(prepared.table_config.protocol(), read_config.protocol());
    }

    #[test]
    fn schema_change_preserves_in_commit_timestamp_enablement() {
        let read_config =
            create_test_table(test_schema_flat(), &[(ENABLE_IN_COMMIT_TIMESTAMPS, "true")]);
        let prepared = add_column(
            &read_config,
            StructField::nullable("added", DataType::STRING),
        )
        .unwrap();
        for key in [
            ENABLE_IN_COMMIT_TIMESTAMPS,
            IN_COMMIT_TIMESTAMP_ENABLEMENT_VERSION,
            IN_COMMIT_TIMESTAMP_ENABLEMENT_TIMESTAMP,
        ] {
            assert_eq!(
                prepared.table_config.metadata().configuration().get(key),
                read_config.metadata().configuration().get(key),
                "{key}"
            );
        }
    }

    #[test]
    fn enabling_column_mapping_name_mode_uses_field_names_as_physical_names() {
        let schema = Arc::new(StructType::new_unchecked([
            StructField::nullable("id", DataType::LONG),
            StructField::nullable(
                "s",
                StructType::new_unchecked([StructField::nullable("inner", DataType::STRING)]),
            ),
            StructField::nullable(
                "arr",
                ArrayType::new(
                    StructType::new_unchecked([StructField::nullable("e", DataType::INTEGER)]),
                    true,
                ),
            ),
            StructField::nullable("m", MapType::new(DataType::STRING, DataType::LONG, true)),
            StructField::nullable("v", DataType::unshredded_variant()),
        ]));
        let read_config = create_test_table(schema, &[]);
        let requested = with_configuration(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        let config = &prepared.table_config;
        assert!(prepared.should_emit_protocol);
        assert!(config.is_feature_supported(&TableFeature::ColumnMapping));
        assert_eq!(config.column_mapping_mode(), ColumnMappingMode::Name);
        struct Collect(Vec<(String, MetadataValue, i64)>);
        impl<'a> SchemaTransform<'a> for Collect {
            transform_output_type!(|'a, T| Cow<'a, T>);
            fn transform_struct_field(&mut self, field: &'a StructField) -> Cow<'a, StructField> {
                let physical_name = field
                    .get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName)
                    .cloned();
                let id = field.get_config_value(&ColumnMetadataKey::ColumnMappingId);
                let Some(MetadataValue::Number(id)) = id else {
                    panic!("missing id on {}: {id:?}", field.name());
                };
                self.0
                    .push((field.name().clone(), physical_name.unwrap(), *id));
                self.recurse_into_struct_field(field)
            }
            fn transform_variant(&mut self, stype: &'a StructType) -> Cow<'a, StructType> {
                Cow::Borrowed(stype)
            }
        }
        let mut collect = Collect(Vec::new());
        let _ = collect.transform_struct(&config.logical_schema());
        let mut ids = Vec::new();
        for (name, physical_name, id) in collect.0 {
            assert_eq!(physical_name, MetadataValue::String(name));
            ids.push(id);
        }
        ids.sort_unstable();
        assert_eq!(ids, (1..=ids.len() as i64).collect::<Vec<_>>());
        assert_eq!(
            config.table_properties().column_mapping_max_column_id,
            Some(ids.len() as i64)
        );
    }

    #[rstest]
    fn enabling_name_mode_replaces_leftover_annotations_and_continues_max_id(
        #[values(None, Some(10))] configured_max_id: Option<i64>,
    ) {
        let created = create_test_table(test_schema_flat(), &[]);
        let stale = StructType::try_new(created.logical_schema().fields().map(|field| {
            field.clone().with_metadata([
                (
                    ColumnMetadataKey::ColumnMappingPhysicalName.as_ref(),
                    MetadataValue::String(format!("col-stale-{}", field.name())),
                ),
                (
                    ColumnMetadataKey::ColumnMappingId.as_ref(),
                    MetadataValue::Number(1),
                ),
            ])
        }))
        .unwrap();
        let mut metadata = created
            .metadata()
            .clone()
            .with_schema(Arc::new(stale))
            .unwrap();
        if let Some(max_id) = configured_max_id {
            metadata =
                metadata.with_configuration_entry(COLUMN_MAPPING_MAX_COLUMN_ID, max_id.to_string());
        }
        let read_config = with_pm(&created, Some(metadata), None);
        let requested = with_configuration(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        let config = &prepared.table_config;
        let base = configured_max_id.unwrap_or(0);
        let mut ids = Vec::new();
        for field in config.logical_schema().fields() {
            assert_eq!(
                field.get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName),
                Some(&MetadataValue::String(field.name().clone()))
            );
            let Some(MetadataValue::Number(id)) =
                field.get_config_value(&ColumnMetadataKey::ColumnMappingId)
            else {
                panic!("missing id on {}", field.name());
            };
            ids.push(*id);
        }
        ids.sort_unstable();
        let field_count = ids.len() as i64;
        assert_eq!(ids, ((base + 1)..=(base + field_count)).collect::<Vec<_>>());
        assert_eq!(
            config.table_properties().column_mapping_max_column_id,
            Some(base + field_count)
        );
    }

    #[rstest]
    #[case::name_to_none(&[(COLUMN_MAPPING_MODE, "name")], &[(COLUMN_MAPPING_MODE, Some("none"))], false, "Changing column mapping mode from 'name' to 'none' is not supported")]
    #[case::none_to_id(&[], &[(COLUMN_MAPPING_MODE, Some("id"))], false, "Changing column mapping mode from 'none' to 'id' is not supported")]
    #[case::name_to_id(&[(COLUMN_MAPPING_MODE, "name")], &[(COLUMN_MAPPING_MODE, Some("id"))], false, "Changing column mapping mode from 'name' to 'id' is not supported")]
    #[case::mode_change_with_schema_change(&[], &[(COLUMN_MAPPING_MODE, Some("name"))], true, "Cannot update mapping mode and perform schema evolution")]
    #[case::enable_row_tracking(&[], &[(ENABLE_ROW_TRACKING, Some("true"))], false, "Row tracking support cannot be changed")]
    #[case::enable_row_tracking_other_case(&[], &[(ENABLE_ROW_TRACKING, Some("TRUE"))], false, "Row tracking support cannot be changed")]
    #[case::disable_row_tracking(&[(ENABLE_ROW_TRACKING, "true")], &[(ENABLE_ROW_TRACKING, Some("false"))], false, "Row tracking support cannot be changed")]
    #[case::remove_row_tracking(&[(ENABLE_ROW_TRACKING, "true")], &[(ENABLE_ROW_TRACKING, None)], false, "Row tracking support cannot be changed")]
    #[case::enable_iceberg_compat_v3(&[], &[(ENABLE_ICEBERG_COMPAT_V3, Some("true"))], false, "Cannot enable delta.enableIcebergCompatV3 on an existing table")]
    #[case::disable_iceberg_compat_v3(&[(ENABLE_ICEBERG_COMPAT_V3, "true")], &[(ENABLE_ICEBERG_COMPAT_V3, Some("false"))], false, "Disabling delta.enableIcebergCompatV3 on an existing table is not allowed")]
    #[case::row_tracking_name_missing(&[(ENABLE_ROW_TRACKING, "true")], &[(MATERIALIZED_ROW_ID_COLUMN_NAME, None)], false, "Row tracking is enabled but the materialized column name")]
    #[case::row_tracking_name_missing_other_case(&[(ENABLE_ROW_TRACKING, "true")], &[(ENABLE_ROW_TRACKING, Some("TRUE")), (MATERIALIZED_ROW_ID_COLUMN_NAME, None)], false, "Row tracking is enabled but the materialized column name")]
    #[case::uniform_without_iceberg_compat(&[], &[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg"))], false, "must be set to \"true\" to enable iceberg uniform format")]
    fn unsupported_update_is_rejected(
        #[case] create_properties: &[(&str, &str)],
        #[case] changes: &[(&str, Option<&str>)],
        #[case] has_schema_changes: bool,
        #[case] expected: &str,
    ) {
        let read_config = create_test_table(test_schema_flat(), create_properties);
        let requested = with_configuration(&read_config, changes);
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, has_schema_changes, None),
            expected,
        );
    }

    #[test]
    fn added_column_conflicting_with_row_tracking_column_name_is_rejected() {
        let read_config = create_test_table(test_schema_flat(), &[(ENABLE_ROW_TRACKING, "true")]);
        let name = read_config
            .metadata()
            .configuration()
            .get(MATERIALIZED_ROW_ID_COLUMN_NAME)
            .unwrap()
            .clone();
        assert_result_error_with_message(
            add_column(&read_config, StructField::nullable(name, DataType::LONG)),
            "is reserved for internal use",
        );
        // The materialized names are retained for unrelated changes.
        let prepared =
            add_column(&read_config, StructField::nullable("added", DataType::LONG)).unwrap();
        for key in [
            MATERIALIZED_ROW_ID_COLUMN_NAME,
            MATERIALIZED_ROW_COMMIT_VERSION_COLUMN_NAME,
        ] {
            assert_eq!(
                prepared.table_config.metadata().configuration().get(key),
                read_config.metadata().configuration().get(key)
            );
        }
    }

    fn iceberg_compat_v2_table() -> TableConfiguration {
        let schema = Arc::new(StructType::new_unchecked([
            StructField::nullable("id", DataType::LONG),
            StructField::nullable("arr", ArrayType::new(DataType::INTEGER, true)),
            StructField::nullable(
                "s",
                StructType::new_unchecked([StructField::nullable(
                    "m",
                    MapType::new(
                        DataType::STRING,
                        ArrayType::new(DataType::INTEGER, true),
                        true,
                    ),
                )]),
            ),
        ]));
        create_test_table(
            schema,
            &[
                (COLUMN_MAPPING_MODE, "name"),
                (ENABLE_ICEBERG_COMPAT_V2, "true"),
            ],
        )
    }

    #[rstest]
    fn iceberg_compat_update_assigns_missing_nested_ids_and_keeps_existing_ones(
        #[values("true", "TRUE")] compat_value: &str,
    ) {
        let created = iceberg_compat_v2_table();
        let expected_arr = nested_ids(&created, "arr");
        assert!(expected_arr.is_some());
        // Drop the nested ids of `arr` to model a table written without them.
        struct DropNestedIds;
        impl<'a> SchemaTransform<'a> for DropNestedIds {
            transform_output_type!(|'a, T| Cow<'a, T>);
            fn transform_struct_field(&mut self, field: &'a StructField) -> Cow<'a, StructField> {
                let mut field = field.clone();
                if field.name() == "arr" {
                    field
                        .metadata
                        .remove(ColumnMetadataKey::ColumnMappingNestedIds.as_ref());
                }
                Cow::Owned(field)
            }
        }
        let stripped = DropNestedIds
            .transform_struct(&created.logical_schema())
            .into_owned();
        let metadata = created
            .metadata()
            .clone()
            .with_schema(Arc::new(stripped))
            .unwrap();
        let read_config = with_pm(&created, Some(metadata), None);
        let read_max_id = read_config
            .table_properties()
            .column_mapping_max_column_id
            .unwrap();

        let requested = with_configuration(
            &read_config,
            &[
                ("app.key", Some("value")),
                (ENABLE_ICEBERG_COMPAT_V2, Some(compat_value)),
            ],
        );
        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        let config = &prepared.table_config;
        assert!(!prepared.should_emit_protocol);
        let Some(MetadataValue::Other(serde_json::Value::Object(arr_ids))) =
            nested_ids(config, "arr")
        else {
            panic!("expected nested ids for arr");
        };
        assert_eq!(arr_ids.len(), 1);
        assert_eq!(
            arr_ids.values().next().unwrap().as_i64(),
            Some(read_max_id + 1)
        );
        assert_eq!(nested_ids(config, "s"), nested_ids(&read_config, "s"));
        assert_eq!(
            config.table_properties().column_mapping_max_column_id,
            Some(read_max_id + 1)
        );
    }

    #[test]
    fn iceberg_compat_update_with_complete_nested_ids_keeps_schema() {
        let read_config = iceberg_compat_v2_table();
        let schema = read_config.logical_schema();
        let mut configuration = read_config.metadata().configuration().clone();
        let assigned = assign_iceberg_compat_nested_ids(&schema, &mut configuration).unwrap();
        assert!(Arc::ptr_eq(&assigned, &schema));
        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();
        assert_eq!(
            prepared.table_config.logical_schema(),
            read_config.logical_schema()
        );
        assert_eq!(
            prepared
                .table_config
                .table_properties()
                .column_mapping_max_column_id,
            read_config.table_properties().column_mapping_max_column_id
        );
    }

    #[test]
    fn iceberg_compat_v2_with_supported_deletion_vectors_is_rejected() {
        let created = iceberg_compat_v2_table();
        let protocol = created.protocol();
        let mut reader_features = protocol.reader_features().unwrap().to_vec();
        reader_features.push(TableFeature::DeletionVectors);
        let mut writer_features = protocol.writer_features().unwrap().to_vec();
        writer_features.push(TableFeature::DeletionVectors);
        let protocol = Protocol::try_new_modern(reader_features, writer_features).unwrap();
        let read_config = with_pm(&created, None, Some(protocol));
        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, false, None),
            "Table features [deletionVectors] are incompatible with icebergCompatV2",
        );
    }

    #[rstest]
    #[case::v2_enabled(&[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg"))], None)]
    #[case::v2_disabled(
        &[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg")), (ENABLE_ICEBERG_COMPAT_V2, Some("false"))],
        Some("must be set to \"true\" to enable iceberg uniform format")
    )]
    fn universal_format_requires_exactly_one_iceberg_compat_version(
        #[case] changes: &[(&str, Option<&str>)],
        #[case] expected_error: Option<&str>,
    ) {
        let read_config = iceberg_compat_v2_table();
        let requested = with_configuration(&read_config, changes);
        let result = prepare_update_table_metadata(&read_config, requested, false, None);
        match expected_error {
            Some(expected) => assert_result_error_with_message(result, expected),
            None => {
                result.unwrap();
            }
        }
    }

    /// Returns a table with a `file` column whose protocol supports only the stable `fileType`
    /// feature, as tables written by other engines may.
    fn stable_file_type_table() -> TableConfiguration {
        let schema = Arc::new(StructType::new_unchecked([
            StructField::nullable("id", DataType::LONG),
            StructField::nullable("f", DataType::file_type()),
        ]));
        let created = create_test_table(schema, &[("app.owner", "kernel")]);
        let to_stable = |features: &[TableFeature]| -> Vec<TableFeature> {
            features
                .iter()
                .map(|feature| match feature {
                    TableFeature::FileTypePreview => TableFeature::FileType,
                    other => other.clone(),
                })
                .collect()
        };
        let protocol = created.protocol();
        let protocol = Protocol::try_new_modern(
            to_stable(protocol.reader_features().unwrap()),
            to_stable(protocol.writer_features().unwrap()),
        )
        .unwrap();
        let read_config = with_pm(&created, None, Some(protocol));
        assert!(read_config.is_feature_supported(&TableFeature::FileType));
        assert!(!read_config.is_feature_supported(&TableFeature::FileTypePreview));
        read_config
    }

    type PrepareUpdate = fn(&TableConfiguration) -> Result<PreparedUpdateTableMetadata>;

    #[rstest]
    #[case::property_added(|c: &TableConfiguration| {
        prepare_update_table_metadata(c, with_configuration(c, &[("app.key", Some("value"))]), false, None)
    })]
    #[case::property_removed(|c: &TableConfiguration| {
        prepare_update_table_metadata(c, with_configuration(c, &[("app.owner", None)]), false, None)
    })]
    #[case::string_column_added(|c: &TableConfiguration| {
        add_column(c, StructField::nullable("added", DataType::STRING))
    })]
    #[case::file_column_added(|c: &TableConfiguration| {
        add_column(c, StructField::nullable("added", DataType::file_type()))
    })]
    fn update_on_stable_file_type_table_keeps_protocol(#[case] update: PrepareUpdate) {
        let read_config = stable_file_type_table();
        let prepared = update(&read_config).unwrap();
        assert!(!prepared.should_emit_protocol);
        assert_eq!(prepared.table_config.protocol(), read_config.protocol());
    }

    #[test]
    fn variant_column_on_preview_variant_table_keeps_protocol() {
        let (_engine, snapshot, _tempdir) = load_test_table("unshredded-variant").unwrap();
        let read_config = snapshot.table_configuration().clone();
        assert!(read_config.is_feature_supported(&TableFeature::VariantTypePreview));
        assert!(!read_config.is_feature_supported(&TableFeature::VariantType));

        let prepared = add_column(
            &read_config,
            StructField::nullable("added", DataType::unshredded_variant()),
        )
        .unwrap();

        assert!(!prepared.should_emit_protocol);
        assert_eq!(prepared.table_config.protocol(), read_config.protocol());
    }

    #[test]
    fn iceberg_compat_update_rewrites_stale_max_column_id() {
        let created = iceberg_compat_v2_table();
        let max_id = created
            .table_properties()
            .column_mapping_max_column_id
            .unwrap();
        let stale = with_configuration(&created, &[(COLUMN_MAPPING_MAX_COLUMN_ID, Some("1"))]);
        let read_config = with_pm(&created, Some(stale), None);

        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        assert_eq!(
            prepared.table_config.logical_schema(),
            read_config.logical_schema()
        );
        assert_eq!(
            prepared
                .table_config
                .table_properties()
                .column_mapping_max_column_id,
            Some(max_id)
        );
    }

    #[test]
    fn enabling_column_mapping_on_legacy_protocol_moves_to_table_features() {
        let (_engine, snapshot, _tempdir) = load_test_table("table-without-dv-small").unwrap();
        let read_config = snapshot.table_configuration().clone();
        assert_eq!(read_config.protocol().min_reader_version(), 1);
        assert_eq!(read_config.protocol().min_writer_version(), 2);
        let requested = with_configuration(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        assert!(prepared.should_emit_protocol);
        let protocol = prepared.table_config.protocol();
        assert_eq!(
            protocol.min_reader_version(),
            TABLE_FEATURES_MIN_READER_VERSION
        );
        assert_eq!(
            protocol.min_writer_version(),
            TABLE_FEATURES_MIN_WRITER_VERSION
        );
        assert_eq!(
            protocol.reader_features(),
            Some([TableFeature::ColumnMapping].as_slice())
        );
        let mut writer_features = protocol.writer_features().unwrap().to_vec();
        writer_features.sort_by_key(|feature| feature.to_string());
        assert_eq!(
            writer_features,
            [
                TableFeature::AppendOnly,
                TableFeature::ColumnMapping,
                TableFeature::Invariants
            ]
        );
        assert_eq!(
            prepared.table_config.column_mapping_mode(),
            ColumnMappingMode::Name
        );
    }

    #[test]
    fn schema_change_never_derives_allow_column_defaults() {
        let read_config = create_test_table(test_schema_flat(), &[]);
        let with_default = StructField::nullable("added", DataType::STRING).with_metadata([(
            ColumnMetadataKey::CurrentDefault.as_ref(),
            MetadataValue::String("'x'".to_string()),
        )]);
        let schema = StructType::try_new(
            read_config
                .logical_schema()
                .fields()
                .cloned()
                .chain([with_default]),
        )
        .unwrap();
        let requested = read_config
            .metadata()
            .clone()
            .with_schema(Arc::new(schema))
            .unwrap();

        let prepared = prepare_update_table_metadata(&read_config, requested, true, None).unwrap();

        assert!(
            !prepared
                .table_config
                .is_feature_supported(&TableFeature::AllowColumnDefaults)
        );
        assert!(!prepared.should_emit_protocol);
    }

    #[test]
    fn leftover_physical_name_conflicting_with_row_tracking_column_is_rejected() {
        let created = create_test_table(test_schema_flat(), &[(ENABLE_ROW_TRACKING, "true")]);
        assert_eq!(created.column_mapping_mode(), ColumnMappingMode::None);
        let name = created
            .metadata()
            .configuration()
            .get(MATERIALIZED_ROW_ID_COLUMN_NAME)
            .unwrap()
            .clone();
        let schema = StructType::try_new(created.logical_schema().fields().map(|field| {
            let mut field = field.clone();
            if field.name() == "id" {
                field.metadata.insert(
                    ColumnMetadataKey::ColumnMappingPhysicalName.as_ref().into(),
                    MetadataValue::String(name.clone()),
                );
            }
            field
        }))
        .unwrap();
        let metadata = created
            .metadata()
            .clone()
            .with_schema(Arc::new(schema))
            .unwrap();
        let read_config = with_pm(&created, Some(metadata), None);
        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, false, None),
            "is reserved for internal use",
        );
    }
}
