//! Protocol and metadata preparation for updates to an existing table. See
//! [`prepare_update_table_metadata`].

use std::collections::HashMap;
use std::sync::Arc;

use super::metadata_validation::validate_metadata_for_write;
use crate::actions::Metadata;
use crate::expressions::ColumnName;
use crate::schema::{DataType, SchemaRef, StructType};
use crate::table_configuration::TableConfiguration;
use crate::table_features::{
    ColumnMappingMode, TableFeature, add_feature_to_lists, add_schema_required_features,
    assign_column_mapping_to_existing_fields, assign_missing_nested_ids,
    check_no_deletion_vectors_support, ensure_domain_metadata_dependency,
    get_column_mapping_mode_from_properties, physical_to_logical_column_name_and_type,
};
use crate::table_properties::{
    COLUMN_MAPPING_MAX_COLUMN_ID, ENABLE_ICEBERG_COMPAT_V3, TableProperties,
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
/// the final schema requires (see [`add_schema_required_features`]), plus `columnMapping` when name
/// mode is enabled. Non-null fields do not add `invariants`. The protocol changes only when a
/// feature is added.
///
/// [`validate_transitions`] rejects unsupported column-mapping, row-tracking and `icebergCompatV3`
/// changes. Callers cannot reach these checks yet: the update property registry rejects the
/// column-mapping, row-tracking and IcebergCompat keys before this runs. Enabling `name` mode uses
/// each field's current name as its physical name, since the existing data files were written with
/// those names.
///
/// When `read_config` has IcebergCompat V2 or V3 enabled and is column-mapped (or this update
/// enables `name` mode), array and map slots without `delta.columnMapping.nested.ids` are assigned
/// ids. Schema changes are rejected on IcebergCompat tables, so this applies to property updates.
///
/// The final configuration is checked by [`validate_final_configuration`]. With schema changes,
/// the clustering columns (`physical_clustering_columns`, by physical name) and
/// `delta.dataSkippingStatsColumns` must still resolve to the same fields.
pub(super) fn prepare_update_table_metadata(
    read_config: &TableConfiguration,
    requested: Metadata,
    has_schema_changes: bool,
    physical_clustering_columns: Option<&[ColumnName]>,
) -> Result<PreparedUpdateTableMetadata> {
    let mut configuration = requested.configuration().clone();
    let enables_column_mapping =
        validate_transitions(read_config, &configuration, has_schema_changes)?;

    let mut schema = requested.parse_schema()?;
    let mut schema_changed = false;
    let configured_max_id =
        TableProperties::from(configuration.iter()).column_mapping_max_column_id;
    let mut max_id = configured_max_id.unwrap_or(0);
    if enables_column_mapping {
        schema = assign_column_mapping_to_existing_fields(&schema, &mut max_id)?;
        schema_changed = true;
    }
    // Gate on the resolved read configuration: a property is ignored when the protocol does not
    // support its feature.
    let column_mapping_active =
        enables_column_mapping || read_config.column_mapping_mode() != ColumnMappingMode::None;
    let assigns_nested_ids = column_mapping_active
        && read_config
            .enabled_iceberg_compat_features()
            .next()
            .is_some();
    if assigns_nested_ids
        && let Some(with_nested_ids) = assign_missing_nested_ids(&schema, &mut max_id)?
    {
        schema = with_nested_ids;
        schema_changed = true;
    }
    // Also repairs a missing or stale `maxColumnId` on an IcebergCompat table.
    if (enables_column_mapping || assigns_nested_ids) && configured_max_id != Some(max_id) {
        configuration.insert(COLUMN_MAPPING_MAX_COLUMN_ID.to_string(), max_id.to_string());
    }
    let schema: SchemaRef = Arc::new(schema);
    let requested = if schema_changed {
        requested.with_schema(schema.clone())?
    } else {
        requested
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

/// Rejects configuration transitions that Kernel does not support on existing tables: the column
/// mapping mode may only change from `none` to `name`, and not together with a schema change, and
/// row tracking and `icebergCompatV3` cannot be enabled or disabled. Returns `true` when the
/// column mapping mode changes from `none` to `name`.
///
/// Compares property values, not resolved feature state: a transition is a change of the value the
/// update requests.
fn validate_transitions(
    read_config: &TableConfiguration,
    new_configuration: &HashMap<String, String>,
    has_schema_changes: bool,
) -> KernelResult<bool> {
    let old_mode = get_column_mapping_mode_from_properties(read_config.metadata().configuration())?;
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
    let old_properties = read_config.table_properties();
    let new_properties = TableProperties::from(new_configuration.iter());
    // Enabling requires backfilling row ids and row commit versions, and disabling cannot be
    // undone.
    if old_properties.enable_row_tracking.unwrap_or(false)
        != new_properties.enable_row_tracking.unwrap_or(false)
    {
        return Err(KernelError::unsupported(
            "Row tracking support cannot be changed once the table is created.",
        ));
    }
    match (
        old_properties.enable_iceberg_compat_v3.unwrap_or(false),
        new_properties.enable_iceberg_compat_v3.unwrap_or(false),
    ) {
        (false, true) => Err(KernelError::unsupported(format!(
            "Cannot enable {ENABLE_ICEBERG_COMPAT_V3} on an existing table. Enablement is only \
             supported upon table creation."
        ))),
        (true, false) => Err(KernelError::unsupported(format!(
            "Disabling {ENABLE_ICEBERG_COMPAT_V3} on an existing table is not allowed."
        ))),
        _ => Ok(old_mode != new_mode),
    }
}

/// Runs [`validate_metadata_for_write`] and [`check_no_deletion_vectors_support`].
fn validate_final_configuration(table_config: &TableConfiguration) -> Result<()> {
    validate_metadata_for_write(table_config)?;
    // TODO: decide whether CREATE TABLE should also reject supported but inactive deletion
    // vectors, then move this into `validate_metadata_for_write`. The final protocol retains every
    // read-protocol feature, so this also rejects deletion vectors that only the read protocol
    // supports.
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
/// not resolve. Names match exactly if `exact` is set, and case-insensitively otherwise. A path
/// into a `file` column ends at that column: its sub-fields carry no column-mapping IDs.
fn column_mapping_ids_at_path(
    schema: &StructType,
    path: &ColumnName,
    exact: bool,
) -> Option<Vec<i64>> {
    let mut ids = Vec::new();
    let mut in_file = false;
    schema
        .visit_fields_of_path_by(
            path,
            |fields, name| {
                if exact {
                    fields.field(name)
                } else {
                    fields
                        .fields()
                        .find(|field| field.name().eq_ignore_ascii_case(name))
                }
            },
            |field| {
                if !in_file {
                    ids.push(field.column_mapping_id());
                }
                in_file |= matches!(field.data_type(), DataType::File(_));
            },
        )
        .ok()?;
    ids.into_iter().collect()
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
        find_max_column_id_in_schema,
    };
    use crate::table_properties::{
        COLUMN_MAPPING_MODE, ENABLE_DELETION_VECTORS, ENABLE_ICEBERG_COMPAT_V2,
        ENABLE_IN_COMMIT_TIMESTAMPS, ENABLE_ROW_TRACKING, IN_COMMIT_TIMESTAMP_ENABLEMENT_TIMESTAMP,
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
    fn metadata_with_changes(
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
        #[values(
            checked_in_table_without_dv_small as fn() -> TableConfiguration,
            kernel_created_table_with_dv_and_append_only
        )]
        read_config: fn() -> TableConfiguration,
    ) {
        assert_schema_change_derives_type_feature_and_retains_existing_features(
            added,
            read_config(),
        );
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
            checked_in_table("cdf-column-mapping-name-mode"),
        );
    }

    /// Smoke test: a schema change on a legacy protocol emits a writer 7 protocol. The protocol
    /// shapes are covered by `protocol_with_features_added_keeps_only_supported_implied_features`
    /// and the ALTER TABLE integration tests.
    #[test]
    fn schema_change_on_legacy_protocol_emits_protocol() {
        let (_engine, snapshot, _tempdir) = load_test_table("table-without-dv-small").unwrap();
        let protocol = Protocol::try_new_legacy(2, 2).unwrap();
        let read_config =
            with_protocol_and_metadata(snapshot.table_configuration(), None, Some(protocol));
        let ntz = TableFeature::TimestampWithoutTimezone;

        let prepared = add_column(
            &read_config,
            StructField::nullable("added", DataType::TIMESTAMP_NTZ),
        )
        .unwrap();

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
        assert_eq!(protocol.reader_features(), Some([ntz.clone()].as_slice()));
        assert!(protocol.writer_features().unwrap().contains(&ntz));
    }

    /// A table that supports the other form of a preview/stable feature keeps its protocol when an
    /// added column requires the feature.
    #[rstest]
    #[case::collations(collated_string_field(), TableFeature::Collations)]
    #[case::variant(
        StructField::nullable("added", DataType::unshredded_variant()),
        TableFeature::VariantType
    )]
    #[case::file(
        StructField::nullable("added", DataType::file_type()),
        TableFeature::FileTypePreview
    )]
    fn added_column_on_alternate_form_table_keeps_protocol(
        #[case] added: StructField,
        #[case] derived: TableFeature,
    ) {
        let created = create_test_table(test_schema_flat(), &[]);
        let mut reader_features = created.protocol().reader_features().unwrap().to_vec();
        let mut writer_features = created.protocol().writer_features().unwrap().to_vec();
        add_feature_to_lists(
            derived.alternate_form().unwrap(),
            &mut reader_features,
            &mut writer_features,
        );
        ensure_domain_metadata_dependency(&mut reader_features, &mut writer_features);
        let protocol = Protocol::try_new_modern(reader_features, writer_features).unwrap();
        let read_config = with_protocol_and_metadata(&created, None, Some(protocol));
        assert!(!read_config.is_feature_supported(&derived));

        let prepared = add_column(&read_config, added).unwrap();

        assert!(!prepared.should_emit_protocol);
        assert_eq!(prepared.table_config.protocol(), read_config.protocol());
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
        let read_config = with_protocol_and_metadata(loaded, None, Some(protocol));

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
    fn with_protocol_and_metadata(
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

    fn checked_in_table(name: &str) -> TableConfiguration {
        let (_engine, snapshot, _tempdir) = load_test_table(name).unwrap();
        snapshot.table_configuration().clone()
    }

    fn checked_in_table_without_dv_small() -> TableConfiguration {
        checked_in_table("table-without-dv-small")
    }

    fn kernel_created_table_with_dv_and_append_only() -> TableConfiguration {
        create_test_table(
            test_schema_flat(),
            &[
                (ENABLE_DELETION_VECTORS, "true"),
                ("delta.appendOnly", "true"),
            ],
        )
    }

    fn assert_schema_change_derives_type_feature_and_retains_existing_features(
        added: (DataType, TableFeature),
        read_config: TableConfiguration,
    ) {
        let (data_type, feature) = added;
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
        let requested = metadata_with_changes(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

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
        let read_config = with_protocol_and_metadata(&created, Some(metadata), None);
        let requested = metadata_with_changes(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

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
    #[case::disable_row_tracking(&[(ENABLE_ROW_TRACKING, "true")], &[(ENABLE_ROW_TRACKING, Some("false"))], false, "Row tracking support cannot be changed")]
    #[case::row_tracking_to_value_that_does_not_parse_as_true(&[(ENABLE_ROW_TRACKING, "true")], &[(ENABLE_ROW_TRACKING, Some("TRUE"))], false, "Row tracking support cannot be changed")]
    #[case::iceberg_compat_v3_to_value_that_does_not_parse_as_true(&[(ENABLE_ICEBERG_COMPAT_V3, "true")], &[(ENABLE_ICEBERG_COMPAT_V3, Some("TRUE"))], false, "Disabling delta.enableIcebergCompatV3 on an existing table is not allowed")]
    #[case::remove_row_tracking(&[(ENABLE_ROW_TRACKING, "true")], &[(ENABLE_ROW_TRACKING, None)], false, "Row tracking support cannot be changed")]
    #[case::enable_iceberg_compat_v3(&[], &[(ENABLE_ICEBERG_COMPAT_V3, Some("true"))], false, "Cannot enable delta.enableIcebergCompatV3 on an existing table")]
    #[case::disable_iceberg_compat_v3(&[(ENABLE_ICEBERG_COMPAT_V3, "true")], &[(ENABLE_ICEBERG_COMPAT_V3, Some("false"))], false, "Disabling delta.enableIcebergCompatV3 on an existing table is not allowed")]
    #[case::row_tracking_name_missing(&[(ENABLE_ROW_TRACKING, "true")], &[(MATERIALIZED_ROW_ID_COLUMN_NAME, None)], false, "Row tracking is enabled but the materialized column name")]
    #[case::uniform_without_iceberg_compat(&[], &[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg"))], false, "to enable iceberg uniform format")]
    fn unsupported_update_is_rejected(
        #[case] create_properties: &[(&str, &str)],
        #[case] changes: &[(&str, Option<&str>)],
        #[case] has_schema_changes: bool,
        #[case] expected: &str,
    ) {
        let read_config = create_test_table(test_schema_flat(), create_properties);
        let requested = metadata_with_changes(&read_config, changes);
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

    /// UniForm and the IcebergCompat write checks read the same parsed property, so a value that
    /// does not parse as a boolean enables neither.
    #[test]
    fn uniform_rejects_iceberg_compat_value_that_does_not_parse_as_true() {
        let read_config = iceberg_compat_v2_table();
        let requested = metadata_with_changes(
            &read_config,
            &[
                (ENABLE_ICEBERG_COMPAT_V2, Some("TRUE")),
                (UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg")),
            ],
        );
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, false, None),
            "to enable iceberg uniform format",
        );
    }

    /// Properties whose feature the protocol does not support do not trigger nested-id assignment.
    #[rstest]
    #[case::iceberg_compat_unsupported(&[(COLUMN_MAPPING_MODE, "name")])]
    #[case::column_mapping_unsupported(&[])]
    fn property_update_ignores_unsupported_iceberg_compat_or_column_mapping(
        #[case] create_properties: &[(&str, &str)],
    ) {
        let schema = Arc::new(StructType::new_unchecked([StructField::nullable(
            "arr",
            ArrayType::new(DataType::INTEGER, true),
        )]));
        let created = create_test_table(schema, create_properties);
        let read_config = with_protocol_and_metadata(
            &created,
            Some(metadata_with_changes(
                &created,
                &[
                    (COLUMN_MAPPING_MODE, Some("name")),
                    (ENABLE_ICEBERG_COMPAT_V2, Some("true")),
                ],
            )),
            None,
        );
        assert!(!read_config.is_feature_supported(&TableFeature::IcebergCompatV2));

        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        let config = &prepared.table_config;
        assert!(!prepared.should_emit_protocol);
        assert_eq!(config.logical_schema(), read_config.logical_schema());
        assert_eq!(
            config.table_properties().column_mapping_max_column_id,
            read_config.table_properties().column_mapping_max_column_id
        );
    }

    /// The metadata of `config` with the nested ids of `arr` dropped, modelling a table written
    /// without them.
    fn without_arr_nested_ids(config: &TableConfiguration) -> Metadata {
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
            .transform_struct(&config.logical_schema())
            .into_owned();
        config
            .metadata()
            .clone()
            .with_schema(Arc::new(stripped))
            .unwrap()
    }

    /// A protocol that supports `icebergCompatV2` does not get nested ids when the property does
    /// not parse as `true`.
    #[rstest]
    fn property_update_skips_nested_ids_when_iceberg_compat_is_not_enabled(
        #[values("TRUE", "false")] compat_value: &str,
    ) {
        let created = iceberg_compat_v2_table();
        let metadata = without_arr_nested_ids(&created)
            .with_configuration_entry(ENABLE_ICEBERG_COMPAT_V2, compat_value.to_string());
        let read_config = with_protocol_and_metadata(&created, Some(metadata), None);
        assert!(read_config.is_feature_supported(&TableFeature::IcebergCompatV2));
        assert!(!read_config.is_feature_enabled(&TableFeature::IcebergCompatV2));

        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare_update_table_metadata(&read_config, requested, false, None).unwrap();

        assert_eq!(nested_ids(&prepared.table_config, "arr"), None);
        assert_eq!(
            prepared
                .table_config
                .table_properties()
                .column_mapping_max_column_id,
            read_config.table_properties().column_mapping_max_column_id
        );
    }

    /// UniForm requires a supported IcebergCompat feature, not only the property.
    #[test]
    fn uniform_without_supported_iceberg_compat_feature_is_rejected() {
        let created = create_test_table(test_schema_flat(), &[(COLUMN_MAPPING_MODE, "name")]);
        let read_config = with_protocol_and_metadata(
            &created,
            Some(metadata_with_changes(
                &created,
                &[
                    (ENABLE_ICEBERG_COMPAT_V2, Some("true")),
                    (UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg")),
                ],
            )),
            None,
        );
        assert!(!read_config.is_feature_supported(&TableFeature::IcebergCompatV2));

        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, false, None),
            "to enable iceberg uniform format",
        );
    }

    #[test]
    fn iceberg_compat_update_assigns_missing_nested_ids_and_keeps_existing_ones() {
        let created = iceberg_compat_v2_table();
        let expected_arr = nested_ids(&created, "arr");
        assert!(expected_arr.is_some());
        let metadata = without_arr_nested_ids(&created);
        let read_config = with_protocol_and_metadata(&created, Some(metadata), None);
        let read_max_id = read_config
            .table_properties()
            .column_mapping_max_column_id
            .unwrap();

        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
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
        let mut max_id = 0;
        assert!(
            assign_missing_nested_ids(&schema, &mut max_id)
                .unwrap()
                .is_none()
        );
        assert_eq!(max_id, find_max_column_id_in_schema(&schema).unwrap());
        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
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
        let read_config = with_protocol_and_metadata(&created, None, Some(protocol));
        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, false, None),
            "Table features [deletionVectors] are incompatible with icebergCompatV2",
        );
    }

    #[rstest]
    #[case::v2_enabled(&[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg"))], None)]
    #[case::v2_disabled(
        &[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg")), (ENABLE_ICEBERG_COMPAT_V2, Some("false"))],
        Some("to enable iceberg uniform format")
    )]
    fn universal_format_requires_exactly_one_iceberg_compat_version(
        #[case] changes: &[(&str, Option<&str>)],
        #[case] expected_error: Option<&str>,
    ) {
        let read_config = iceberg_compat_v2_table();
        let requested = metadata_with_changes(&read_config, changes);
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
        let read_config = with_protocol_and_metadata(&created, None, Some(protocol));
        assert!(read_config.is_feature_supported(&TableFeature::FileType));
        assert!(!read_config.is_feature_supported(&TableFeature::FileTypePreview));
        read_config
    }

    type PrepareUpdate = fn(&TableConfiguration) -> Result<PreparedUpdateTableMetadata>;

    #[rstest]
    #[case::property_added(|c: &TableConfiguration| {
        prepare_update_table_metadata(c, metadata_with_changes(c, &[("app.key", Some("value"))]), false, None)
    })]
    #[case::property_removed(|c: &TableConfiguration| {
        prepare_update_table_metadata(c, metadata_with_changes(c, &[("app.owner", None)]), false, None)
    })]
    #[case::string_column_added(|c: &TableConfiguration| {
        add_column(c, StructField::nullable("added", DataType::STRING))
    })]
    fn update_on_stable_file_type_table_keeps_protocol(#[case] update: PrepareUpdate) {
        let read_config = stable_file_type_table();
        let prepared = update(&read_config).unwrap();
        assert!(!prepared.should_emit_protocol);
        assert_eq!(prepared.table_config.protocol(), read_config.protocol());
    }

    #[rstest]
    fn iceberg_compat_update_rewrites_stale_or_missing_max_column_id(
        #[values(Some("1"), None)] configured: Option<&str>,
    ) {
        let created = iceberg_compat_v2_table();
        let max_id = created
            .table_properties()
            .column_mapping_max_column_id
            .unwrap();
        let stale = metadata_with_changes(&created, &[(COLUMN_MAPPING_MAX_COLUMN_ID, configured)]);
        let read_config = with_protocol_and_metadata(&created, Some(stale), None);

        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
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
        let requested = metadata_with_changes(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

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
        let read_config = with_protocol_and_metadata(&created, Some(metadata), None);
        let requested = metadata_with_changes(&read_config, &[("app.key", Some("value"))]);
        assert_result_error_with_message(
            prepare_update_table_metadata(&read_config, requested, false, None),
            "is reserved for internal use",
        );
    }
}
