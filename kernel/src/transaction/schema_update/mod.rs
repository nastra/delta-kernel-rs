//! Validates a complete replacement schema for an existing table and derives the metadata that
//! commits it.
//!
//! Fields are identified by column-mapping ID, so the supplied schema must carry the IDs and
//! physical names of the fields it keeps (as returned by
//! [`Snapshot::schema`](crate::Snapshot::schema)). Fields without column-mapping metadata are new
//! and receive fresh identities; Kernel never accepts a caller-chosen identity for a new field.

use std::collections::HashMap;
use std::sync::Arc;

use self::type_widening::AllowedTypeWidening;
use crate::actions::Metadata;
use crate::expressions::ColumnName;
use crate::schema::diff::{FieldChange, FieldChangeType, FieldUpdate, SchemaDiff};
use crate::schema::validation::validate_schema;
use crate::schema::{ArrayType, ColumnMetadataKey, DataType, MapType, StructField, StructType};
use crate::table_configuration::TableConfiguration;
use crate::table_features::{
    ColumnMappingMode, TableFeature, max_column_id_seed, missing_max_column_id,
    physical_to_logical_column_name_and_type, try_assign_flat_column_mapping_info,
    validate_max_column_id_property,
};
use crate::transaction::schema_evolution::{
    metadata_with_schema, reject_generated_or_identity_metadata, reject_metadata_columns,
};
use crate::transforms::{SchemaTransform, transform_output_type};
use crate::utils::require;
use crate::{KernelError, KernelResult};

mod type_widening;

/// Replaces the table schema with `schema` and returns the evolved metadata.
///
/// Supported changes are nullable field additions, drops, renames, reordering within a struct,
/// non-protocol metadata changes such as comments, nullability relaxation, and type widening (see
/// [`type_widening::record_type_changes`]). Existing fields keep their column-mapping IDs and
/// physical names; new fields get fresh IDs above `delta.columnMapping.maxColumnId`. The property
/// never decreases and is also raised when it is below the largest ID in the current schema.
///
/// The result is not validated against the table protocol; callers derive any required protocol
/// features and validate the final table configuration.
pub(crate) fn evolve_metadata_to_schema(
    table_config: &TableConfiguration,
    schema: &StructType,
) -> KernelResult<Metadata> {
    let column_mapping_mode = table_config.column_mapping_mode();
    // Without column mapping, fields have no stable identity across renames and drops.
    require!(
        column_mapping_mode != ColumnMappingMode::None,
        KernelError::unsupported(
            "Updating the table schema requires column mapping to be enabled on the table"
        )
    );
    // CHECK constraints name columns in SQL by logical name, so a rename or drop could leave a
    // constraint on a missing column, or bind it to a re-added column of the same name.
    require!(
        !table_config.has_check_constraints(),
        KernelError::unsupported(
            "Updating the table schema is not supported on tables with CHECK constraints"
        )
    );
    let current_schema = table_config.logical_schema();
    let configured_max_column_id = table_config
        .table_properties()
        .column_mapping_max_column_id
        .ok_or_else(missing_max_column_id)?;
    validate_max_column_id_property(configured_max_column_id)?;
    let mut max_column_id = max_column_id_seed(configured_max_column_id, &current_schema);

    // Dropping every column would leave a table that can no longer be scanned, and re-added columns
    // get fresh identities, so the data would be lost.
    require!(
        schema.fields().next().is_some(),
        KernelError::schema(
            "Cannot update the schema: the schema must contain at least one column"
        )
    );
    for field in schema.fields() {
        reject_metadata_columns(field)?;
    }
    let mut current_fields = HashMap::new();
    for_each_struct_field(&current_schema, |field| {
        current_fields.extend(field.column_mapping_id().map(|id| (id, field)));
        Ok(())
    })?;
    for_each_struct_field(schema, |field| {
        reject_caller_assigned_column_mapping_metadata(field, &current_fields)
    })?;
    let schema = assign_field_identities(
        schema,
        &current_fields,
        &mut max_column_id,
        // Property updates cannot change the type widening or IcebergCompat keys on an existing
        // table, so the read configuration is also the final one.
        allowed_type_widening(table_config),
        &[],
    )?;
    let diff = SchemaDiff::new(&current_schema, &schema)
        .map_err(|e| KernelError::schema(format!("Invalid schema update: {e}")))?;
    // Updates first: a field moved into an added struct is reported as a move, not as an addition.
    for update in &diff.updated_fields {
        validate_field_update(update)?;
    }
    for added in &diff.added_fields {
        validate_added_field(added)?;
    }
    validate_partition_columns_unchanged(table_config.metadata(), &current_schema, &schema)?;
    // Property updates cannot enable change data feed on an existing table, so the read
    // configuration decides the reserved-name check. The `delta.dataSkippingStatsColumns` check
    // runs on the final configuration in the builder, see `validate_schema_references_retained`.
    validate_schema(
        &schema,
        column_mapping_mode,
        table_config.is_feature_enabled(&TableFeature::ChangeDataFeed),
    )?;

    let new_max_column_id = (max_column_id > configured_max_column_id).then_some(max_column_id);
    metadata_with_schema(table_config, Arc::new(schema), new_max_column_id)
}

/// Returns the type changes `table_config` permits.
///
/// Type widening requires the `typeWidening` or `typeWidening-preview` feature to be supported
/// and `delta.enableTypeWidening` to be `true`. The Iceberg V2 subset applies while
/// `icebergCompatV1` or `icebergCompatV2` is supported, as the protocol's type widening writer
/// requirements state, or while `icebergCompatV3` is enabled, as its RFC states. `build()` rejects
/// schema updates on tables that enable `icebergCompatV2` or `icebergCompatV3` before this runs.
fn allowed_type_widening(table_config: &TableConfiguration) -> AllowedTypeWidening {
    let enabled = [
        TableFeature::TypeWidening,
        TableFeature::TypeWideningPreview,
    ]
    .iter()
    .any(|feature| table_config.is_feature_enabled(feature));
    if !enabled {
        return AllowedTypeWidening::Disabled;
    }
    let iceberg_compat = [TableFeature::IcebergCompatV1, TableFeature::IcebergCompatV2]
        .iter()
        .any(|feature| table_config.is_feature_supported(feature))
        || table_config.is_feature_enabled(&TableFeature::IcebergCompatV3);
    if iceberg_compat {
        AllowedTypeWidening::IcebergV2
    } else {
        AllowedTypeWidening::Delta
    }
}

/// Rejects a schema change after which a column reference of the final table configuration no
/// longer resolves to the same field.
///
/// `physical_clustering_columns` are the clustering columns in effect after the transaction, by
/// physical name. Renaming a clustering column keeps its physical name and therefore its
/// clustering reference; dropping it would leave a dangling reference.
/// `delta.dataSkippingStatsColumns` names columns by logical path, so its entries must not be
/// dropped or renamed.
pub(crate) fn validate_schema_references_retained(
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

/// Rejects column-mapping metadata that does not identify an existing field.
///
/// Kernel assigns the identity of new fields. A caller-chosen ID or physical name could belong to
/// a field dropped earlier, whose values existing data files still contain.
fn reject_caller_assigned_column_mapping_metadata(
    field: &StructField,
    current_fields: &HashMap<i64, &StructField>,
) -> KernelResult<()> {
    let annotations = field.validate_and_extract_existing_column_mapping_annotations()?;
    match (annotations.id, annotations.physical_name) {
        (None, None) => Ok(()),
        (Some(id), Some(_)) if current_fields.contains_key(&id) => Ok(()),
        (Some(id), Some(_)) => Err(KernelError::schema(format!(
            "Field '{}' has column mapping id {id}, which does not belong to an existing field. \
             Omit column mapping metadata from new fields; Kernel assigns it",
            field.name()
        ))),
        _ => Err(KernelError::schema(format!(
            "Field '{}' must carry both `{}` and `{}`, or neither",
            field.name(),
            ColumnMetadataKey::ColumnMappingId.as_ref(),
            ColumnMetadataKey::ColumnMappingPhysicalName.as_ref(),
        ))),
    }
}

/// Returns `schema` with the column-mapping identities and Kernel-maintained metadata of every
/// field.
///
/// A field without a column-mapping ID is new: it and its nested fields get fresh IDs and physical
/// names, advancing `max_column_id`. A retained field keeps its identity and takes the current
/// field's Parquet field ids and nested column-mapping ids, so a caller's copy can neither drop nor
/// change them. A retained field that omits its `delta.typeChanges` history keeps the current one:
/// the protocol requires writers to preserve it, and a caller-built schema may not carry it. A
/// history that differs from the current one is rejected, and each type change of a retained field
/// is validated and recorded by [`type_widening::record_type_changes`].
fn assign_field_identities(
    schema: &StructType,
    current_fields: &HashMap<i64, &StructField>,
    max_column_id: &mut i64,
    widening: AllowedTypeWidening,
    parent: &[&str],
) -> KernelResult<StructType> {
    let fields = schema
        .fields()
        .map(|field| {
            // Retained fields skip `try_assign_flat_column_mapping_info`, which rejects the
            // Kernel-maintained nested ids they may carry.
            let Some(id) = field.column_mapping_id() else {
                return try_assign_flat_column_mapping_info(field, max_column_id);
            };
            let path = [parent, &[field.name().as_str()]].concat();
            let mut field = field.clone();
            if let Some(current) = current_fields.get(&id) {
                inherit_kernel_managed_metadata(&mut field, current);
                type_widening::record_type_changes(current, &mut field, &path.join("."), widening)?;
            }
            field.data_type = assign_identities_in_type(
                &field.data_type,
                current_fields,
                max_column_id,
                widening,
                &path,
            )?;
            Ok(field)
        })
        .collect::<KernelResult<Vec<_>>>()?;
    StructType::try_new(fields)
}

fn assign_identities_in_type(
    data_type: &DataType,
    current_fields: &HashMap<i64, &StructField>,
    max_column_id: &mut i64,
    widening: AllowedTypeWidening,
    path: &[&str],
) -> KernelResult<DataType> {
    let mut assign = |data_type: &DataType, segment: &str| {
        let path = [path, &[segment]].concat();
        assign_identities_in_type(data_type, current_fields, max_column_id, widening, &path)
    };
    Ok(match data_type {
        DataType::Struct(struct_type) => {
            assign_field_identities(struct_type, current_fields, max_column_id, widening, path)?
                .into()
        }
        DataType::Array(array_type) => ArrayType::new(
            assign(array_type.element_type(), "element")?,
            array_type.contains_null(),
        )
        .into(),
        DataType::Map(map_type) => MapType::new(
            assign(map_type.key_type(), "key")?,
            assign(map_type.value_type(), "value")?,
            map_type.value_contains_null(),
        )
        .into(),
        other => other.clone(),
    })
}

/// Returns `true` for field metadata that Kernel maintains for existing fields: the Parquet field
/// ids and the IcebergCompat nested column-mapping ids.
fn is_kernel_maintained_id_key(key: &str) -> bool {
    key.starts_with("parquet.field.") || key == ColumnMetadataKey::ColumnMappingNestedIds.as_ref()
}

/// Copies the Kernel-maintained metadata of `current` onto its retained copy `field`.
fn inherit_kernel_managed_metadata(field: &mut StructField, current: &StructField) {
    let type_changes = ColumnMetadataKey::TypeChanges.as_ref();
    if let Some(history) = current.metadata.get(type_changes) {
        field
            .metadata
            .entry(type_changes.into())
            .or_insert_with(|| history.clone());
    }
    field
        .metadata
        .retain(|key, _| !is_kernel_maintained_id_key(key.as_str()));
    field.metadata.extend(
        current
            .metadata
            .iter()
            .filter(|(key, _)| is_kernel_maintained_id_key(key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone())),
    );
}

/// Validates a field that is new in the updated schema, including its nested fields.
fn validate_added_field(added: &FieldChange) -> KernelResult<()> {
    let path = &added.path;
    // Existing data files do not contain the field, so readers must be able to return NULL.
    require!(
        added.field.is_nullable(),
        KernelError::schema(format!(
            "Cannot add non-nullable field '{path}': existing data files do not contain it"
        ))
    );
    reject_generated_or_identity_metadata(&added.field)?;
    for_each_struct_field_in(&added.field, |field| {
        // Every new struct field must be nullable, including fields nested in structs, arrays, and
        // maps of the added field.
        require!(
            field.is_nullable(),
            KernelError::schema(format!(
                "Cannot add non-nullable field '{}' under '{path}': existing data files do not \
                 contain it",
                field.name()
            ))
        );
        require!(
            field
                .get_config_value(&ColumnMetadataKey::CurrentDefault)
                .is_none(),
            KernelError::schema(format!(
                "Cannot add field '{}' under '{path}' with a default value",
                field.name()
            ))
        );
        // Kernel maintains these for existing fields; a new field has no history or file ids.
        let managed_key = [
            ColumnMetadataKey::TypeChanges,
            ColumnMetadataKey::ParquetFieldId,
            ColumnMetadataKey::ParquetFieldNestedIds,
            ColumnMetadataKey::InternalColumn,
        ]
        .into_iter()
        .find(|key| field.get_config_value(key).is_some());
        if let Some(key) = managed_key {
            return Err(KernelError::schema(format!(
                "Cannot add field '{}' under '{path}' with Kernel-managed metadata '{}'",
                field.name(),
                key.as_ref()
            )));
        }
        Ok(())
    })
}

/// Validates the changes to a field that exists in both schemas.
fn validate_field_update(update: &FieldUpdate) -> KernelResult<()> {
    let path = &update.path;
    for change in &update.change_types {
        match change {
            // Collation annotations are keyed by the field's logical name.
            FieldChangeType::Renamed
                if update
                    .before
                    .get_config_value(&ColumnMetadataKey::Collations)
                    .is_some() =>
            {
                return Err(KernelError::unsupported(format!(
                    "Renaming field '{}' with a collation is not supported",
                    update.before.name()
                )));
            }
            FieldChangeType::Renamed
            | FieldChangeType::NullabilityLoosened
            | FieldChangeType::ContainerNullabilityLoosened => {}
            FieldChangeType::NullabilityTightened
            | FieldChangeType::ContainerNullabilityTightened => {
                return Err(KernelError::schema(format!(
                    "Cannot tighten the nullability of existing field '{path}'"
                )));
            }
            // Validated and recorded by `type_widening::record_type_changes`.
            FieldChangeType::TypeChanged => {}
            FieldChangeType::MetadataChanged => validate_metadata_change(update)?,
            FieldChangeType::Moved { from } => {
                return Err(KernelError::schema(format!(
                    "Cannot move field from '{from}' to '{path}': fields cannot move to a \
                     different parent"
                )));
            }
        }
    }
    Ok(())
}

/// Rejects changes to field metadata that the Delta protocol or Kernel interprets, such as
/// generation expressions, identity, invariants, defaults, and collations. Other metadata, such as
/// comments, may change freely. Column-mapping metadata is validated by the schema diff.
fn validate_metadata_change(update: &FieldUpdate) -> KernelResult<()> {
    let before = &update.before.metadata;
    let after = &update.after.metadata;
    let changed_key = before
        .keys()
        .chain(after.keys())
        .filter(|key| before.get(*key) != after.get(*key))
        // The type-change history is validated by `type_widening::record_type_changes`.
        .filter(|key| key.as_str() != ColumnMetadataKey::TypeChanges.as_ref())
        .find(|key| is_protocol_metadata_key(key.as_str()));
    match changed_key {
        Some(key) => Err(KernelError::schema(format!(
            "Cannot change metadata '{key}' of existing field '{}'",
            update.path
        ))),
        None => Ok(()),
    }
}

fn is_protocol_metadata_key(key: &str) -> bool {
    key.starts_with("delta.") || key.parse::<ColumnMetadataKey>().is_ok()
}

/// Rejects dropping or renaming a partition column, including a rename that only changes case, and
/// a type change whose existing partition values Kernel cannot read.
///
/// Partition columns are recorded by logical name in the metadata, and Kernel resolves them by
/// exact name, so a rename would orphan the partition values of existing files.
fn validate_partition_columns_unchanged(
    metadata: &Metadata,
    current_schema: &StructType,
    schema: &StructType,
) -> KernelResult<()> {
    for column in metadata.partition_columns() {
        let Some(current) = current_schema
            .fields()
            .find(|field| field.name().eq_ignore_ascii_case(column))
        else {
            continue;
        };
        // Column mapping is enabled, so a partition field without an ID means a corrupt schema.
        let id = current.column_mapping_id().ok_or_else(|| {
            KernelError::invalid_protocol(format!(
                "Partition column '{column}' has no column mapping id"
            ))
        })?;
        // Compare with the current field's name: the metadata may spell the column in another
        // case. Matching by ID also rejects dropping the column and re-adding one with the same
        // name, whose new physical name would orphan the existing partition values.
        let updated = schema
            .fields()
            .find(|field| field.column_mapping_id() == Some(id) && field.name() == current.name())
            .ok_or_else(|| {
                KernelError::schema(format!("Cannot drop or rename partition column '{column}'"))
            })?;
        type_widening::validate_partition_column_type_change(
            column,
            current.data_type(),
            updated.data_type(),
        )?;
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

/// Calls `f` for every struct field in `schema`, at any nesting depth.
fn for_each_struct_field<'a>(
    schema: &'a StructType,
    f: impl FnMut(&'a StructField) -> KernelResult<()>,
) -> KernelResult<()> {
    StructFieldVisitor(f).transform_struct(schema)
}

/// Calls `f` for `field` and every struct field nested in it.
fn for_each_struct_field_in<'a>(
    field: &'a StructField,
    f: impl FnMut(&'a StructField) -> KernelResult<()>,
) -> KernelResult<()> {
    StructFieldVisitor(f).transform_struct_field(field)
}

struct StructFieldVisitor<F>(F);

impl<'a, F: FnMut(&'a StructField) -> KernelResult<()>> SchemaTransform<'a>
    for StructFieldVisitor<F>
{
    transform_output_type!(|'a, T| KernelResult<()>);

    fn transform_struct_field(&mut self, field: &'a StructField) -> KernelResult<()> {
        (self.0)(field)?;
        self.recurse_into_struct_field(field)
    }

    // The fields inside variant and file values are part of the type, not table columns: they
    // carry no column-mapping identity and may be non-nullable.
    fn transform_variant(&mut self, _: &'a StructType) -> KernelResult<()> {
        Ok(())
    }

    fn transform_file(&mut self, _: &'a StructType) -> KernelResult<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use serde_json::{Value, json};

    use super::*;
    use crate::schema::{DataType, MetadataValue};
    use crate::unit_test_utils::{MockProtocolBuilder, MockTableConfigurationBuilder};

    fn field_with_id(name: &str, id: i64) -> StructField {
        let mut field = StructField::nullable(name, DataType::STRING);
        field.metadata.insert(
            ColumnMetadataKey::ColumnMappingId.as_ref().into(),
            MetadataValue::Number(id),
        );
        field
    }

    #[rstest::rstest]
    #[case::unchanged("part", DataType::STRING, true)]
    #[case::renamed("partition", DataType::STRING, false)]
    #[case::unreadable_type_change("part", DataType::INTEGER, false)]
    fn partition_columns_recorded_in_another_case_are_matched_by_the_field_name(
        #[case] updated_name: &str,
        #[case] updated_type: DataType,
        #[case] accepted: bool,
    ) {
        let current = StructType::try_new([field_with_id("part", 1)]).unwrap();
        let updated = StructType::try_new([StructField {
            data_type: updated_type,
            ..field_with_id(updated_name, 1)
        }])
        .unwrap();
        // The metadata spells the partition column in a different case than the schema.
        let metadata = Metadata::try_new(
            None,
            None,
            Arc::new(current.clone()),
            vec!["PART".to_string()],
            0,
            HashMap::new(),
        )
        .unwrap();
        let result = validate_partition_columns_unchanged(&metadata, &current, &updated);
        assert_eq!(result.is_ok(), accepted, "{result:?}");
    }

    #[test]
    fn changing_the_history_of_a_nested_field_is_rejected() {
        let history = |changes: Value| {
            [(
                ColumnMetadataKey::TypeChanges.as_ref(),
                MetadataValue::Other(changes),
            )]
        };
        let nested = |data_type: DataType, changes: Value| {
            let inner = StructField {
                data_type,
                ..field_with_id("a", 2)
            }
            .add_metadata(history(changes));
            StructType::try_new([StructField {
                data_type: StructType::try_new([inner]).unwrap().into(),
                ..field_with_id("s", 1)
            }])
            .unwrap()
        };
        let current = nested(
            DataType::SHORT,
            json!([{ "fromType": "byte", "toType": "short" }]),
        );
        // The caller widens `s.a` and replaces its history instead of keeping it.
        let updated = nested(
            DataType::INTEGER,
            json!([{ "fromType": "short", "toType": "integer" }]),
        );
        let mut current_fields = HashMap::new();
        for_each_struct_field(&current, |field| {
            current_fields.extend(field.column_mapping_id().map(|id| (id, field)));
            Ok(())
        })
        .unwrap();
        let error = assign_field_identities(
            &updated,
            &current_fields,
            &mut 2,
            AllowedTypeWidening::Delta,
            &[],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Cannot change metadata 'delta.typeChanges' of existing field 's.a'"),
            "{error}"
        );
    }

    const TYPE_WIDENING: (&str, &str) = ("delta.enableTypeWidening", "true");

    #[rstest::rstest]
    #[case::not_enabled(&[], &[TableFeature::TypeWidening], AllowedTypeWidening::Disabled)]
    #[case::enabled(&[TYPE_WIDENING], &[TableFeature::TypeWidening], AllowedTypeWidening::Delta)]
    #[case::preview_enabled(
        &[TYPE_WIDENING],
        &[TableFeature::TypeWideningPreview],
        AllowedTypeWidening::Delta
    )]
    #[case::property_without_feature(&[TYPE_WIDENING], &[], AllowedTypeWidening::Disabled)]
    #[case::iceberg_compat_v2_supported_not_enabled(
        &[TYPE_WIDENING],
        &[TableFeature::TypeWidening, TableFeature::ColumnMapping, TableFeature::IcebergCompatV2],
        AllowedTypeWidening::IcebergV2
    )]
    #[case::iceberg_compat_v1_supported(
        &[TYPE_WIDENING],
        &[TableFeature::TypeWidening, TableFeature::ColumnMapping, TableFeature::IcebergCompatV1],
        AllowedTypeWidening::IcebergV2
    )]
    #[case::iceberg_compat_v3_supported_not_enabled(
        &[TYPE_WIDENING],
        &[TableFeature::TypeWidening, TableFeature::ColumnMapping, TableFeature::IcebergCompatV3],
        AllowedTypeWidening::Delta
    )]
    #[case::iceberg_compat_v3_enabled(
        &[TYPE_WIDENING, ("delta.enableIcebergCompatV3", "true")],
        &[TableFeature::TypeWidening, TableFeature::ColumnMapping, TableFeature::IcebergCompatV3],
        AllowedTypeWidening::IcebergV2
    )]
    #[case::iceberg_compat_v3_property_without_feature(
        &[TYPE_WIDENING, ("delta.enableIcebergCompatV3", "true")],
        &[TableFeature::TypeWidening, TableFeature::ColumnMapping],
        AllowedTypeWidening::Delta
    )]
    fn allowed_type_widening_follows_type_widening_and_iceberg_compat(
        #[case] properties: &[(&str, &str)],
        #[case] features: &[TableFeature],
        #[case] expected: AllowedTypeWidening,
    ) {
        let table_config = MockTableConfigurationBuilder::new()
            .with_properties(properties.iter().copied())
            .with_protocol(
                MockProtocolBuilder::new()
                    .with_features(features.iter().cloned())
                    .build(),
            )
            .build();
        assert_eq!(allowed_type_widening(&table_config), expected);
    }
}
