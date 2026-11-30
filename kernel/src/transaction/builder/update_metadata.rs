//! Protocol and metadata preparation for updates to an existing table.
//!
//! [`prepare_update_table_metadata`] takes the requested metadata of an update (the read
//! snapshot's metadata with the schema and property changes applied), derives the protocol
//! features that the final schema and a clustering request require, validates the transition from
//! the read snapshot, and validates the final table configuration.

use std::collections::HashMap;
use std::sync::Arc;

use crate::actions::{Metadata, Protocol};
use crate::schema::{ColumnMetadataKey, MetadataValue, SchemaRef, StructField};
use crate::table_configuration::TableConfiguration;
use crate::table_features::{
    ColumnMappingMode, FeatureType, IcebergCompatValidationContext, LEGACY_WRITER_FEATURES,
    TABLE_FEATURES_MIN_READER_VERSION, TABLE_FEATURES_MIN_WRITER_VERSION,
    TableFeature, V2_VALIDATOR, V3_VALIDATOR, add_feature_to_lists, add_schema_required_features,
    assign_column_mapping_to_existing_fields, assign_iceberg_compat_nested_ids,
    check_no_deletion_vectors_support, ensure_domain_metadata_dependency,
    extract_enabled_reader_features, get_column_mapping_mode_from_properties,
    validate_iceberg_compat_if_needed,
};
use crate::table_properties::{
    ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3, ENABLE_ROW_TRACKING,
    MATERIALIZED_ROW_COMMIT_VERSION_COLUMN_NAME, MATERIALIZED_ROW_ID_COLUMN_NAME,
    UNIVERSAL_FORMAT_ENABLED_FORMATS,
};
use crate::{KernelError, KernelResult, Result};

/// The values `delta.universalFormat.enabledFormats` may list.
const UNIVERSAL_FORMATS: [&str; 2] = ["hudi", "iceberg"];

/// What an update asks of [`prepare_update_table_metadata`] besides its requested metadata.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct UpdateMetadataIntent {
    /// The update changes the schema, so it emits a Metadata action. Column mapping cannot be
    /// enabled in the same update.
    pub(super) has_schema_changes: bool,
    /// Emit a Metadata action even if the prepared metadata equals the read snapshot's, for
    /// example for property changes that repeat current values.
    pub(super) force_emit_metadata: bool,
    /// Add the `clustering` feature and its `domainMetadata` dependency.
    pub(super) clustering_required: bool,
}

impl UpdateMetadataIntent {
    /// Whether the update needs [`prepare_update_table_metadata`]. An update without metadata or
    /// clustering changes skips it, so a plain write never commits a metadata rewrite.
    pub(super) fn requires_preparation(&self) -> bool {
        self.has_schema_changes || self.force_emit_metadata || self.clustering_required
    }
}

/// Table configuration that an update to an existing table commits.
#[derive(Debug)]
pub(super) struct PreparedUpdateTableMetadata {
    pub(super) table_config: TableConfiguration,
    /// `true` if the protocol differs from the read snapshot's protocol.
    pub(super) should_emit_protocol: bool,
    /// `true` if the update changes the schema, forces emission, or the metadata differs from the
    /// read snapshot's. Preparation
    /// can rewrite metadata that the update did not change, for example IcebergCompat nested ids.
    pub(super) should_emit_metadata: bool,
}

/// Derives and validates the table configuration for `requested`, the metadata an update commits.
///
/// `requested` is the read snapshot's metadata with the schema and property changes of the update
/// applied. The result retains every protocol feature of `read_config` and adds the features the
/// final schema requires, using the same rules as CREATE TABLE, plus `columnMapping` when name
/// mode is enabled. If [`UpdateMetadataIntent::clustering_required`] is set, it also adds
/// `clustering` (and its `domainMetadata` dependency). The protocol changes only when a feature is
/// added.
///
/// Supported transitions from `read_config`:
/// - The column mapping mode may only change from `none` to `name`, and not together with a schema
///   change. Enabling `name` assigns ids to the existing fields and uses their current names as
///   physical names, since the existing data files were written with those names.
/// - Row tracking and `icebergCompatV3` cannot be enabled or disabled.
/// - When column mapping and IcebergCompat V2 or V3 are enabled, array and map slots without
///   `delta.columnMapping.nested.ids` are assigned ids.
///
/// The final configuration must be writable by Kernel and pass the IcebergCompat write checks
/// (including the rejection of `deletionVectors` support on `icebergCompatV2` tables), the
/// row-tracking column-name checks, and the UniForm configuration checks.
pub(super) fn prepare_update_table_metadata(
    read_config: &TableConfiguration,
    requested: Metadata,
    intent: UpdateMetadataIntent,
) -> Result<PreparedUpdateTableMetadata> {
    let mut configuration = requested.configuration().clone();
    validate_transitions(read_config, &configuration, intent.has_schema_changes)?;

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
    if intent.clustering_required {
        add_feature_to_lists(
            TableFeature::ClusteredTable,
            &mut reader_features,
            &mut writer_features,
        );
    }
    ensure_domain_metadata_dependency(&mut reader_features, &mut writer_features);
    // Either form of a preview/stable feature satisfies a derived feature: adding the stable form
    // next to a supported preview could break clients that only understand the preview, and adding
    // the preview next to a supported stable form would upgrade the protocol on every update.
    reader_features.retain(|feature| !read_config.is_feature_supported_in_any_form(feature));
    writer_features.retain(|feature| !read_config.is_feature_supported_in_any_form(feature));
    let should_emit_protocol = !writer_features.is_empty();
    let metadata = requested.with_configuration(configuration);
    let should_emit_metadata = intent.has_schema_changes
        || intent.force_emit_metadata
        || metadata != *read_config.metadata();
    let table_config = if should_emit_protocol {
        TableConfiguration::try_new(
            metadata,
            upgrade_protocol(read_config, reader_features, writer_features)?,
            read_config.table_root().clone(),
            read_config.version(),
        )?
    } else {
        TableConfiguration::try_new_with_schema(read_config, metadata, schema)?
    };
    validate_final_configuration(&table_config)?;
    Ok(PreparedUpdateTableMetadata {
        table_config,
        should_emit_protocol,
        should_emit_metadata,
    })
}

/// Reads a boolean table property case-insensitively, so that a value such as `TRUE` cannot slip
/// past the transition checks.
fn is_property_true(configuration: &HashMap<String, String>, key: &str) -> bool {
    configuration
        .get(key)
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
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

/// Validates the configuration an update commits.
fn validate_final_configuration(table_config: &TableConfiguration) -> Result<()> {
    table_config.ensure_write_supported()?;
    for validator in [&V2_VALIDATOR, &V3_VALIDATOR] {
        validate_iceberg_compat_if_needed(
            table_config,
            validator,
            IcebergCompatValidationContext::Write,
        )?;
    }
    // Only metadata updates run this check; CREATE TABLE still accepts inactive deletion vectors
    // (upstream #3225). The final protocol retains every feature of the read protocol, so this also
    // rejects deletion vectors that only the read protocol supports.
    check_no_deletion_vectors_support(table_config)?;
    validate_universal_format(table_config.metadata().configuration())?;
    validate_row_tracking_column_names(table_config)?;
    Ok(())
}

/// Requires exactly one of `icebergCompatV2` and `icebergCompatV3` to be enabled when
/// `delta.universalFormat.enabledFormats` contains `iceberg`, and at most one whenever the property
/// is set, and rejects values other than `iceberg` and `hudi`.
fn validate_universal_format(configuration: &HashMap<String, String>) -> KernelResult<()> {
    let Some(value) = configuration.get(UNIVERSAL_FORMAT_ENABLED_FORMATS) else {
        return Ok(());
    };
    // Trailing empty segments are dropped, as Java's `String.split` does, so `iceberg,` is valid.
    let mut segments: Vec<&str> = value.split(',').collect();
    while segments.last() == Some(&"") {
        segments.pop();
    }
    let formats: Vec<&str> = segments.into_iter().map(str::trim).collect();
    if formats
        .iter()
        .any(|format| !UNIVERSAL_FORMATS.contains(format))
    {
        return Err(KernelError::generic(format!(
            "Invalid value for table property '{UNIVERSAL_FORMAT_ENABLED_FORMATS}': '{value}'. \
             Each value must be in the set: {UNIVERSAL_FORMATS:?}"
        )));
    }
    let iceberg_enabled = formats.contains(&"iceberg");
    let compat_keys = [ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3];
    let enabled_compat_count = compat_keys
        .iter()
        .filter(|key| is_property_true(configuration, key))
        .count();
    if iceberg_enabled && enabled_compat_count == 0 {
        return Err(KernelError::generic(format!(
            "Invalid value for table property '{UNIVERSAL_FORMAT_ENABLED_FORMATS}': One of {} \
             must be set to \"true\" to enable iceberg uniform format.",
            compat_keys.join(" or ")
        )));
    }
    if enabled_compat_count > 1 {
        return Err(KernelError::generic(format!(
            "Invalid value for table property '{UNIVERSAL_FORMAT_ENABLED_FORMATS}': '{}' cannot \
             be enabled at the same time.",
            compat_keys.join("' and '")
        )));
    }
    Ok(())
}

/// Requires materialized row-tracking column names when row tracking is enabled, and rejects
/// configured names that equal a top-level logical or physical column name, whether or not row
/// tracking is enabled.
fn validate_row_tracking_column_names(table_config: &TableConfiguration) -> KernelResult<()> {
    let configuration = table_config.metadata().configuration();
    let row_tracking_enabled = is_property_true(configuration, ENABLE_ROW_TRACKING);
    let schema = table_config.logical_schema();
    let column_mapping_mode = table_config.column_mapping_mode();
    for key in [
        MATERIALIZED_ROW_ID_COLUMN_NAME,
        MATERIALIZED_ROW_COMMIT_VERSION_COLUMN_NAME,
    ] {
        let Some(name) = configuration.get(key) else {
            if row_tracking_enabled {
                return Err(KernelError::generic(format!(
                    "Row tracking is enabled but the materialized column name `{key}` is missing."
                )));
            }
            continue;
        };
        // Other writers resolve a physical-name annotation whenever it is present, including one
        // left over on a table with column mapping disabled.
        let conflicts = |field: &StructField| {
            let annotated =
                match field.get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName) {
                    Some(MetadataValue::String(physical_name)) => Some(physical_name),
                    _ => None,
                };
            field.name() == name
                || field.physical_name(column_mapping_mode) == name
                || annotated == Some(name)
        };
        if schema.fields().any(conflicts) {
            return Err(KernelError::generic(format!(
                "Cannot use column name '{name}' because it is reserved for internal use"
            )));
        }
    }
    Ok(())
}

/// Adds `new_reader_features` and `new_writer_features` to the protocol of `table_config`,
/// retaining every feature the protocol already supports, including features implied by legacy
/// versions.
///
/// The result always uses writer version 7. A legacy reader version (1 or 2) is kept unless a
/// reader-writer feature is added, which moves it to version 3 with explicit reader features; a
/// reader version 3 protocol keeps its explicit reader features.
fn upgrade_protocol(
    table_config: &TableConfiguration,
    new_reader_features: Vec<TableFeature>,
    new_writer_features: Vec<TableFeature>,
) -> KernelResult<Protocol> {
    let protocol = table_config.protocol();
    let mut writer_features = match protocol.writer_features() {
        Some(features) => features.to_vec(),
        None => LEGACY_WRITER_FEATURES
            .iter()
            .filter(|feature| table_config.is_feature_supported(feature))
            .cloned()
            .collect(),
    };
    writer_features.extend(new_writer_features);
    let reader_features = (protocol.min_reader_version() == TABLE_FEATURES_MIN_READER_VERSION
        || !new_reader_features.is_empty())
    .then(|| {
        // A legacy reader version implies reader features that need a matching writer version,
        // such as `columnMapping` on reader 2 with writer 2, so keep only supported ones. On reader
        // version 3 the filter keeps every listed feature.
        let mut features: Vec<_> = extract_enabled_reader_features(protocol)
            .into_iter()
            .filter(|feature| table_config.is_feature_supported(feature))
            .collect();
        features.extend(new_reader_features);
        // Every reader-writer feature must also be a reader feature. This also repairs the
        // delta-spark shape with `columnMapping` listed only in `writerFeatures` (#3110).
        for feature in &writer_features {
            if feature.feature_type() == FeatureType::ReaderWriter && !features.contains(feature) {
                features.push(feature.clone());
            }
        }
        features
    });
    let min_reader_version = if reader_features.is_some() {
        TABLE_FEATURES_MIN_READER_VERSION
    } else {
        protocol.min_reader_version()
    };
    Protocol::try_new(
        min_reader_version,
        TABLE_FEATURES_MIN_WRITER_VERSION,
        reader_features,
        Some(writer_features),
    )
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use rstest::rstest;
    use strum::IntoEnumIterator as _;

    use super::*;
    use crate::clustering::resolve_physical_clustering_columns;
    use crate::committer::FileSystemCommitter;
    use crate::engine::sync::SyncEngine;
    use crate::expressions::column_name;
    use crate::object_store::memory::InMemory;
    use crate::schema::{ArrayType, DataType, MapType, StructField, StructType, schema_ref};
    use crate::table_properties::{
        COLUMN_MAPPING_MAX_COLUMN_ID, COLUMN_MAPPING_MODE, ENABLE_DELETION_VECTORS,
        ENABLE_IN_COMMIT_TIMESTAMPS, IN_COMMIT_TIMESTAMP_ENABLEMENT_TIMESTAMP,
        IN_COMMIT_TIMESTAMP_ENABLEMENT_VERSION,
    };
    use crate::transaction::create_table::create_table;
    use crate::transaction::data_layout::DataLayout;
    use crate::transaction::schema_evolution::{SchemaOperation, evolve_metadata};
    use crate::transforms::{SchemaTransform, transform_output_type};
    use crate::unit_test_utils::{load_test_table, test_schema_flat};

    fn intent(has_schema_changes: bool, clustering_required: bool) -> UpdateMetadataIntent {
        UpdateMetadataIntent {
            has_schema_changes,
            clustering_required,
            ..Default::default()
        }
    }

    /// Prepares an update without schema, forced-emission, or clustering intent.
    fn prepare(
        read_config: &TableConfiguration,
        requested: Metadata,
    ) -> Result<PreparedUpdateTableMetadata> {
        prepare_update_table_metadata(read_config, requested, UpdateMetadataIntent::default())
    }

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
        prepare_update_table_metadata(read_config, metadata, intent(true, false))
    }

    /// Returns the read metadata with `changes` applied: `Some` sets a key, `None` removes it.
    /// Stands in for property updates that the public setters do not accept yet.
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

    fn assert_error_contains<T: std::fmt::Debug>(result: Result<T>, expected: &str) {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains(expected),
            "error={error}, expected={expected}"
        );
    }

    fn nested_ids(config: &TableConfiguration, field: &str) -> Option<MetadataValue> {
        config
            .logical_schema()
            .field(field)
            .unwrap()
            .get_config_value(&ColumnMetadataKey::ColumnMappingNestedIds)
            .cloned()
    }

    /// Enabling column mapping with clustering required upgrades the protocol in one pass, and
    /// clustering columns resolve to the physical names that enabling `name` assigns: the current
    /// names. Calls the preparation directly because the property setters reject
    /// `delta.columnMapping.mode`.
    #[rstest]
    fn enabling_column_mapping_with_clustering_required(
        #[values(DataLayout::None, DataLayout::clustered(["id"]))] layout: DataLayout,
    ) {
        let engine = SyncEngine::new_with_store(Arc::new(InMemory::new()));
        let schema = schema_ref! {
            nullable "id": INTEGER,
            nullable "address": {
                nullable "city": STRING,
            },
        };
        let read_config = create_table("memory:///", schema, "test", true)
            .with_data_layout(layout)
            .build(&engine, Box::new(FileSystemCommitter::new()))
            .unwrap()
            .commit(&engine)
            .unwrap()
            .unwrap_post_commit_snapshot()
            .table_configuration()
            .clone();
        assert!(!read_config.is_feature_supported(&TableFeature::ColumnMapping));
        let requested = with_configuration(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

        let prepared =
            prepare_update_table_metadata(&read_config, requested, intent(false, true)).unwrap();

        assert!(prepared.should_emit_protocol);
        let table_config = &prepared.table_config;
        for feature in [
            TableFeature::ColumnMapping,
            TableFeature::ClusteredTable,
            TableFeature::DomainMetadata,
        ] {
            assert!(table_config.is_feature_supported(&feature), "{feature}");
        }
        assert_eq!(table_config.column_mapping_mode(), ColumnMappingMode::Name);
        let city = column_name!("address.city");
        let physical = resolve_physical_clustering_columns(
            table_config.logical_schema_ref(),
            std::slice::from_ref(&city),
            table_config.column_mapping_mode(),
        )
        .unwrap();
        assert_eq!(physical, vec![city]);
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
        let read_config = with_protocol(
            snapshot.table_configuration(),
            Protocol::try_new_legacy(reader_version, 2).unwrap(),
        );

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
        assert!(writer_features.contains(&expected_added), "{expected_added} not added");
        assert!(
            expected_added
                .alternate_form()
                .is_none_or(|other| !writer_features.contains(&other))
        );
        for retained in [TableFeature::AppendOnly, TableFeature::Invariants] {
            assert!(writer_features.contains(&retained), "{retained} was dropped");
        }
        assert!(!writer_features.contains(&TableFeature::ColumnMapping));
    }

    /// Runs under default features, unlike the add-column test on the same reader-2/writer-5
    /// table, which needs `check-constraints-in-dev` to write.
    #[test]
    fn upgrade_protocol_keeps_supported_implied_legacy_reader_features() {
        let (_engine, snapshot, _tempdir) =
            load_test_table("cdf-column-mapping-name-mode").unwrap();
        let read_config = snapshot.table_configuration();
        assert_eq!(read_config.protocol().min_reader_version(), 2);
        assert!(read_config.is_feature_supported(&TableFeature::ColumnMapping));
        let ntz = TableFeature::TimestampWithoutTimezone;

        let protocol = upgrade_protocol(read_config, vec![ntz.clone()], vec![ntz.clone()]).unwrap();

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
        let read_config = with_protocol(
            &created,
            Protocol::try_new_modern(protocol.reader_features().unwrap().to_vec(), writer_features)
                .unwrap(),
        );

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
        let read_config = TableConfiguration::try_new(
            loaded.metadata().clone(),
            Protocol::try_new_modern(
                Vec::<TableFeature>::new(),
                [TableFeature::AppendOnly, TableFeature::ColumnMapping],
            )
            .unwrap(),
            loaded.table_root().clone(),
            loaded.version(),
        )
        .unwrap();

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

    fn with_protocol(config: &TableConfiguration, protocol: Protocol) -> TableConfiguration {
        TableConfiguration::try_new_from(config, None, Some(protocol), config.version()).unwrap()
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

        let prepared = prepare(&read_config, requested).unwrap();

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
    #[case::uniform_without_iceberg_compat(&[], &[(UNIVERSAL_FORMAT_ENABLED_FORMATS, Some("iceberg"))], false, "must be set to \"true\" to enable iceberg uniform format")]
    fn unsupported_update_is_rejected(
        #[case] create_properties: &[(&str, &str)],
        #[case] changes: &[(&str, Option<&str>)],
        #[case] has_schema_changes: bool,
        #[case] expected: &str,
    ) {
        let read_config = create_test_table(test_schema_flat(), create_properties);
        let requested = with_configuration(&read_config, changes);
        assert_error_contains(
            prepare_update_table_metadata(
                &read_config,
                requested,
                intent(has_schema_changes, false),
            ),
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
        assert_error_contains(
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

    #[test]
    fn iceberg_compat_update_assigns_missing_nested_ids_and_keeps_existing_ones() {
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
        let read_config = TableConfiguration::try_new(
            created
                .metadata()
                .clone()
                .with_schema(Arc::new(stripped))
                .unwrap(),
            created.protocol().clone(),
            created.table_root().clone(),
            created.version(),
        )
        .unwrap();
        let read_max_id = read_config
            .table_properties()
            .column_mapping_max_column_id
            .unwrap();

        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare(&read_config, requested).unwrap();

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
        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare(&read_config, requested).unwrap();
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
        let read_config = TableConfiguration::try_new(
            created.metadata().clone(),
            Protocol::try_new_modern(reader_features, writer_features).unwrap(),
            created.table_root().clone(),
            created.version(),
        )
        .unwrap();
        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        assert_error_contains(
            prepare(&read_config, requested),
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
        let result = prepare(&read_config, requested);
        match expected_error {
            Some(expected) => assert_error_contains(result, expected),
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
        let read_config = TableConfiguration::try_new(
            created.metadata().clone(),
            protocol,
            created.table_root().clone(),
            created.version(),
        )
        .unwrap();
        assert!(read_config.is_feature_supported(&TableFeature::FileType));
        assert!(!read_config.is_feature_supported(&TableFeature::FileTypePreview));
        read_config
    }

    type PrepareUpdate = fn(&TableConfiguration) -> Result<PreparedUpdateTableMetadata>;

    #[rstest]
    #[case::property_added(|c: &TableConfiguration| {
        prepare(c, with_configuration(c, &[("app.key", Some("value"))]))
    })]
    #[case::property_removed(|c: &TableConfiguration| {
        prepare(c, with_configuration(c, &[("app.owner", None)]))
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
        let read_config = TableConfiguration::try_new(
            stale,
            created.protocol().clone(),
            created.table_root().clone(),
            created.version(),
        )
        .unwrap();

        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        let prepared = prepare(&read_config, requested).unwrap();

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

    /// Preparation emits Metadata when emission is forced or when it rewrites the metadata, here
    /// the stale max column id; an update that only adds a feature emits none.
    #[rstest]
    fn should_emit_metadata_is_forced_or_reflects_rewrite(
        #[values(false, true)] force_emit_metadata: bool,
        #[values(false, true)] stale: bool,
        #[values(false, true)] clustering_required: bool,
    ) {
        let created = iceberg_compat_v2_table();
        let read_config = if stale {
            TableConfiguration::try_new(
                with_configuration(&created, &[(COLUMN_MAPPING_MAX_COLUMN_ID, Some("1"))]),
                created.protocol().clone(),
                created.table_root().clone(),
                created.version(),
            )
            .unwrap()
        } else {
            created
        };
        let requested = read_config.metadata().clone();

        let intent = UpdateMetadataIntent {
            force_emit_metadata,
            clustering_required,
            ..Default::default()
        };

        let prepared = prepare_update_table_metadata(&read_config, requested, intent).unwrap();

        assert_eq!(prepared.should_emit_metadata, force_emit_metadata || stale);
        assert_eq!(prepared.should_emit_protocol, clustering_required);
        assert_eq!(
            prepared
                .table_config
                .is_feature_supported(&TableFeature::ClusteredTable),
            clustering_required
        );
    }

    #[rstest]
    #[case::iceberg_with_one_compat_version("iceberg", &[(ENABLE_ICEBERG_COMPAT_V2, "true")], None)]
    #[case::hudi("hudi", &[], None)]
    #[case::empty("", &[], None)]
    #[case::trailing_comma("iceberg,", &[(ENABLE_ICEBERG_COMPAT_V2, "true")], None)]
    #[case::whitespace_around_formats(" iceberg , hudi ", &[(ENABLE_ICEBERG_COMPAT_V2, "true")], None)]
    #[case::empty_interior_format(
        "iceberg,,hudi",
        &[(ENABLE_ICEBERG_COMPAT_V2, "true")],
        Some("Each value must be in the set")
    )]
    #[case::unknown_format(
        "iceberg,delta",
        &[(ENABLE_ICEBERG_COMPAT_V2, "true")],
        Some("Each value must be in the set: [\"hudi\", \"iceberg\"]")
    )]
    #[case::both_compat_versions(
        "iceberg",
        &[(ENABLE_ICEBERG_COMPAT_V2, "true"), (ENABLE_ICEBERG_COMPAT_V3, "true")],
        Some("'delta.enableIcebergCompatV2' and 'delta.enableIcebergCompatV3' cannot be enabled at \
              the same time")
    )]
    #[case::both_compat_versions_without_iceberg(
        "hudi",
        &[(ENABLE_ICEBERG_COMPAT_V2, "true"), (ENABLE_ICEBERG_COMPAT_V3, "true")],
        Some("cannot be enabled at the same time")
    )]
    fn validate_universal_format_checks_formats_and_compat_versions(
        #[case] formats: &str,
        #[case] properties: &[(&str, &str)],
        #[case] expected_error: Option<&str>,
    ) {
        let mut configuration: HashMap<String, String> = properties
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        configuration.insert(
            UNIVERSAL_FORMAT_ENABLED_FORMATS.to_string(),
            formats.to_string(),
        );
        let result = validate_universal_format(&configuration).map_err(crate::Error::from);
        match expected_error {
            Some(expected) => assert_error_contains(result, expected),
            None => result.unwrap(),
        }
    }

    #[test]
    fn enabling_column_mapping_on_legacy_protocol_moves_to_table_features() {
        let (_engine, snapshot, _tempdir) = load_test_table("table-without-dv-small").unwrap();
        let read_config = snapshot.table_configuration().clone();
        assert_eq!(read_config.protocol().min_reader_version(), 1);
        assert_eq!(read_config.protocol().min_writer_version(), 2);
        let requested = with_configuration(&read_config, &[(COLUMN_MAPPING_MODE, Some("name"))]);

        let prepared = prepare(&read_config, requested).unwrap();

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

        let prepared =
            prepare_update_table_metadata(&read_config, requested, intent(true, false)).unwrap();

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
        let read_config = TableConfiguration::try_new(
            created
                .metadata()
                .clone()
                .with_schema(Arc::new(schema))
                .unwrap(),
            created.protocol().clone(),
            created.table_root().clone(),
            created.version(),
        )
        .unwrap();
        let requested = with_configuration(&read_config, &[("app.key", Some("value"))]);
        assert_error_contains(
            prepare(&read_config, requested),
            "is reserved for internal use",
        );
    }
}
