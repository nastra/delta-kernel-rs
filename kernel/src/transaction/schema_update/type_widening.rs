//! Type widening for complete schema updates: validates type changes of retained fields and
//! records them in the `delta.typeChanges` history of each field.
//!
//! Mirrors Delta Kernel Java's `TypeWideningChecker.isWideningSupported` and the type-change
//! bookkeeping in `SchemaUtils.computeSchemaChangesById`.

use serde_json::Value;

use crate::schema::{
    ColumnMetadataKey, DataType, MetadataValue, PrimitiveType, StructField, StructType,
};
use crate::table_features::is_iceberg_allowed_type_change;
use crate::utils::require;
use crate::{KernelError, KernelResult};

/// The type changes a table permits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AllowedTypeWidening {
    /// Type widening is not enabled.
    Disabled,
    /// Every widening the Delta protocol supports.
    Delta,
    /// Only the widenings Iceberg V2 supports.
    IcebergV2,
}

/// Rejects type changes of partition columns whose existing partition values Kernel cannot parse
/// as the new type. Partition values are stored as strings in the log, and Kernel parses neither a
/// date string as a `timestamp_ntz` nor a decimal string whose scale differs from the target scale.
pub(super) fn validate_partition_column_type_changes<'a>(
    partition_columns: impl IntoIterator<Item = &'a String>,
    current_schema: &StructType,
    schema: &StructType,
) -> KernelResult<()> {
    use PrimitiveType::*;
    for column in partition_columns {
        // Like the partition drop check, resolve the column case-insensitively and follow it by
        // column-mapping ID.
        let Some(current) = current_schema
            .fields()
            .find(|field| field.name().eq_ignore_ascii_case(column))
        else {
            continue;
        };
        let Some(updated) = schema.fields().find(|field| {
            field.column_mapping_id().is_some()
                && field.column_mapping_id() == current.column_mapping_id()
        }) else {
            continue;
        };
        let (DataType::Primitive(from), DataType::Primitive(to)) =
            (current.data_type(), updated.data_type())
        else {
            continue;
        };
        let readable = match (from, to) {
            (Decimal(from), Decimal(to)) => from.scale() == to.scale(),
            (Byte | Short | Integer | Long, Decimal(to)) => to.scale() == 0,
            (Date, TimestampNtz) => false,
            _ => true,
        };
        require!(
            readable,
            KernelError::unsupported(format!(
                "Cannot change the type of partition column '{column}' from {from} to {to}: \
                 Kernel cannot read the existing partition values as the new type"
            ))
        );
    }
    Ok(())
}

/// A type change recorded in `delta.typeChanges`.
struct TypeChange {
    from_type: DataType,
    to_type: DataType,
    /// Path from the field to the changed array element or map key or value, if any.
    field_path: Option<String>,
}

/// Validates the type change from `current` to its retained copy `field` and appends each change
/// to the `delta.typeChanges` history of `field`.
///
/// `field` must carry the history of `current` unchanged; a caller that omits it inherits it in
/// `assign_field_identities`. A primitive type of the field, or of an array element or map key or
/// value inside it, may only change by a widening the Delta protocol supports, and only when
/// `widening` permits it. Each change is recorded with a `fieldPath` when it is inside an array or
/// map. Nested struct fields carry their own history.
pub(super) fn record_type_changes(
    current: &StructField,
    field: &mut StructField,
    path: &str,
    widening: AllowedTypeWidening,
) -> KernelResult<()> {
    let key = ColumnMetadataKey::TypeChanges.as_ref();
    require!(
        current.metadata.get(key) == field.metadata.get(key),
        KernelError::schema(format!(
            "Cannot change metadata '{key}' of existing field '{path}'"
        ))
    );
    let mut changes = Vec::new();
    collect_type_changes(
        current.data_type(),
        field.data_type(),
        &mut Vec::new(),
        path,
        &mut changes,
    )?;
    let Some(first) = changes.first() else {
        return Ok(());
    };
    match widening {
        AllowedTypeWidening::Disabled => {
            return Err(KernelError::schema(format!(
                "Cannot change the type of existing field '{path}' from {} to {}: type widening \
                 is not enabled on the table",
                first.from_type, first.to_type
            )));
        }
        AllowedTypeWidening::IcebergV2 => {
            if let Some(change) = changes
                .iter()
                .find(|change| !is_iceberg_allowed_type_change(&change.from_type, &change.to_type))
            {
                return Err(KernelError::schema(format!(
                    "Cannot change the type of existing field '{path}' from {} to {}: tables that \
                     support icebergCompatV1 or V2, or enable icebergCompatV3, only allow type \
                     changes that Iceberg V2 supports",
                    change.from_type, change.to_type
                )));
            }
        }
        AllowedTypeWidening::Delta => {}
    }
    let mut history = match field.metadata.get(key) {
        None => Vec::new(),
        Some(MetadataValue::Other(Value::Array(history))) => history.clone(),
        Some(other) => {
            return Err(KernelError::schema(format!(
                "Field '{path}' has a non-array `{key}` annotation: {other}"
            )));
        }
    };
    for change in changes {
        history.push(change.into_json()?);
    }
    field
        .metadata
        .insert(key.into(), MetadataValue::Other(Value::Array(history)));
    Ok(())
}

impl TypeChange {
    fn into_json(self) -> KernelResult<Value> {
        let mut change = serde_json::Map::new();
        change.insert("fromType".into(), serde_json::to_value(&self.from_type)?);
        change.insert("toType".into(), serde_json::to_value(&self.to_type)?);
        if let Some(path) = self.field_path {
            change.insert("fieldPath".into(), Value::String(path));
        }
        Ok(Value::Object(change))
    }
}

/// Collects the primitive type changes between `current` and `updated`, descending through array
/// elements and map keys and values but not into structs, whose fields have their own identity.
fn collect_type_changes(
    current: &DataType,
    updated: &DataType,
    container_path: &mut Vec<&'static str>,
    field_path: &str,
    out: &mut Vec<TypeChange>,
) -> KernelResult<()> {
    let mut descend = |segment: &'static str,
                       current: &DataType,
                       updated: &DataType,
                       out: &mut Vec<TypeChange>| {
        container_path.push(segment);
        let result = collect_type_changes(current, updated, container_path, field_path, out);
        container_path.pop();
        result
    };
    match (current, updated) {
        (DataType::Struct(_), DataType::Struct(_)) => Ok(()),
        (DataType::Array(current), DataType::Array(updated)) => descend(
            "element",
            current.element_type(),
            updated.element_type(),
            out,
        ),
        (DataType::Map(current), DataType::Map(updated)) => {
            descend("key", current.key_type(), updated.key_type(), out)?;
            descend("value", current.value_type(), updated.value_type(), out)
        }
        _ if current == updated => Ok(()),
        (DataType::Primitive(from), DataType::Primitive(to))
            if from.is_protocol_type_widening(to) =>
        {
            out.push(TypeChange {
                from_type: current.clone(),
                to_type: updated.clone(),
                field_path: (!container_path.is_empty()).then(|| container_path.join(".")),
            });
            Ok(())
        }
        _ => {
            let location = match container_path.is_empty() {
                true => String::new(),
                false => format!(" at '{}'", container_path.join(".")),
            };
            Err(KernelError::schema(format!(
                "Cannot change the type of existing field '{field_path}'{location} from {current} \
                 to {updated}"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::schema::{ArrayType, MapType};

    #[rstest]
    #[case::top_level(
        DataType::INTEGER,
        DataType::LONG,
        json!({ "fromType": "integer", "toType": "long" })
    )]
    #[case::array_element(
        ArrayType::new(DataType::INTEGER, true).into(),
        ArrayType::new(DataType::LONG, true).into(),
        json!({ "fromType": "integer", "toType": "long", "fieldPath": "element" })
    )]
    #[case::map_value_in_array(
        ArrayType::new(MapType::new(DataType::STRING, DataType::FLOAT, true), true).into(),
        ArrayType::new(MapType::new(DataType::STRING, DataType::DOUBLE, true), true).into(),
        json!({ "fromType": "float", "toType": "double", "fieldPath": "element.value" })
    )]
    fn type_changes_record_the_container_path(
        #[case] current: DataType,
        #[case] updated: DataType,
        #[case] expected: Value,
    ) {
        let mut changes = Vec::new();
        collect_type_changes(&current, &updated, &mut Vec::new(), "f", &mut changes).unwrap();
        let changes: Vec<_> = changes
            .into_iter()
            .map(|change| change.into_json().unwrap())
            .collect();
        assert_eq!(changes, [expected]);
    }

    #[rstest]
    #[case::array_to_map(
        ArrayType::new(DataType::INTEGER, true).into(),
        MapType::new(DataType::INTEGER, DataType::INTEGER, true).into(),
        "Cannot change the type of existing field 'f' from array<integer> to map<integer, integer>"
    )]
    #[case::narrowing_map_key(
        MapType::new(DataType::LONG, DataType::STRING, true).into(),
        MapType::new(DataType::INTEGER, DataType::STRING, true).into(),
        "Cannot change the type of existing field 'f' at 'key' from long to integer"
    )]
    fn unsupported_type_changes_are_rejected(
        #[case] current: DataType,
        #[case] updated: DataType,
        #[case] expected: &str,
    ) {
        let error = collect_type_changes(&current, &updated, &mut Vec::new(), "f", &mut Vec::new())
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }

    #[test]
    fn partition_column_type_change_check_resolves_the_column_in_any_case() {
        let field_with_id = |data_type: DataType| {
            let mut field = StructField::nullable("d", data_type);
            field.metadata.insert(
                ColumnMetadataKey::ColumnMappingId.as_ref().into(),
                MetadataValue::Number(1),
            );
            field
        };
        let current = StructType::try_new([field_with_id(DataType::DATE)]).unwrap();
        let updated = StructType::try_new([field_with_id(DataType::TIMESTAMP_NTZ)]).unwrap();
        // The metadata records the partition column in a different case than the schema.
        let partition_columns = ["D".to_string()];
        let error = validate_partition_column_type_changes(&partition_columns, &current, &updated)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Cannot change the type of partition column 'D'"),
            "{error}"
        );
    }
}
