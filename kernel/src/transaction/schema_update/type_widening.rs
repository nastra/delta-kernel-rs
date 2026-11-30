//! Type widening for complete schema updates: validates type changes of retained fields and
//! records them in the `delta.typeChanges` history of each field.

use serde_json::Value;

use crate::schema::{
    ColumnMetadataKey, DataType, MetadataValue, PrimitiveType, StructField, TypeChange,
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

/// Rejects a type change of partition column `column` whose existing partition values Kernel
/// cannot parse as the new type. Partition values are stored as strings in the log and parsed with
/// `PrimitiveType::parse_scalar`, which reads neither a date string as a `timestamp_ntz` nor a
/// decimal string whose scale differs from the target scale. So of the protocol widenings, only
/// those that keep the scale (integer and float widenings, decimal precision increases, and integer
/// to decimal with scale 0) are allowed.
pub(super) fn validate_partition_column_type_change(
    column: &str,
    from: &DataType,
    to: &DataType,
) -> KernelResult<()> {
    use PrimitiveType::*;
    let readable = from == to
        || matches!((from, to), (DataType::Primitive(from), DataType::Primitive(to))
        if from.is_protocol_type_widening(to) && match (from, to) {
            (Date, TimestampNtz) => false,
            (Decimal(from), Decimal(to)) => from.scale() == to.scale(),
            (_, Decimal(to)) => to.scale() == 0,
            _ => true,
        });
    require!(
        readable,
        KernelError::unsupported(format!(
            "Cannot change the type of partition column '{column}' from {from} to {to}: Kernel \
             cannot read the existing partition values as the new type"
        ))
    );
    Ok(())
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
    let changes = collect_type_changes(current.data_type(), field.data_type(), &[], path)?;
    let Some(first) = changes.first() else {
        return Ok(());
    };
    match widening {
        AllowedTypeWidening::Disabled => {
            return Err(KernelError::schema(format!(
                "Cannot change the type of existing field '{path}' from {} to {}: type widening \
                 is not enabled on the table; it requires the typeWidening table feature and \
                 delta.enableTypeWidening=true",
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
    let mut history = field.type_change_history(path)?.to_vec();
    for change in changes {
        history.push(serde_json::to_value(change)?);
    }
    field
        .metadata
        .insert(key.into(), MetadataValue::Other(Value::Array(history)));
    Ok(())
}

/// Collects the primitive type changes between `current` and `updated`, descending through array
/// elements and map keys and values but not into structs, whose fields have their own identity.
fn collect_type_changes(
    current: &DataType,
    updated: &DataType,
    container_path: &[&str],
    field_path: &str,
) -> KernelResult<Vec<TypeChange>> {
    let descend = |segment: &str, current: &DataType, updated: &DataType| {
        collect_type_changes(
            current,
            updated,
            &[container_path, &[segment]].concat(),
            field_path,
        )
    };
    match (current, updated) {
        (DataType::Struct(_), DataType::Struct(_)) => Ok(Vec::new()),
        (DataType::Array(current), DataType::Array(updated)) => {
            descend("element", current.element_type(), updated.element_type())
        }
        (DataType::Map(current), DataType::Map(updated)) => {
            let mut changes = descend("key", current.key_type(), updated.key_type())?;
            changes.extend(descend(
                "value",
                current.value_type(),
                updated.value_type(),
            )?);
            Ok(changes)
        }
        _ if current == updated => Ok(Vec::new()),
        (DataType::Primitive(from), DataType::Primitive(to))
            if from.is_protocol_type_widening(to) =>
        {
            Ok(vec![TypeChange {
                from_type: current.clone(),
                to_type: updated.clone(),
                field_path: (!container_path.is_empty()).then(|| container_path.join(".")),
            }])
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
        let changes: Vec<_> = collect_type_changes(&current, &updated, &[], "f")
            .unwrap()
            .into_iter()
            .map(|change| serde_json::to_value(change).unwrap())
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
        let error = collect_type_changes(&current, &updated, &[], "f").unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }

    #[test]
    fn widening_a_field_with_a_non_array_history_is_rejected() {
        let current = StructField::nullable("i", DataType::INTEGER).add_metadata([(
            ColumnMetadataKey::TypeChanges.as_ref(),
            MetadataValue::String("bogus".to_string()),
        )]);
        let mut field = StructField {
            data_type: DataType::LONG,
            ..current.clone()
        };
        let error =
            record_type_changes(&current, &mut field, "i", AllowedTypeWidening::Delta).unwrap_err();
        assert!(error.to_string().contains("non-array"), "{error}");
    }

    fn decimal(precision: u8, scale: u8) -> DataType {
        DataType::decimal(precision, scale).unwrap()
    }

    #[rstest]
    #[case::unchanged(DataType::DATE, DataType::DATE, true)]
    #[case::byte_to_double(DataType::BYTE, DataType::DOUBLE, true)]
    #[case::float_to_double(DataType::FLOAT, DataType::DOUBLE, true)]
    #[case::long_to_decimal(DataType::LONG, decimal(20, 0), true)]
    #[case::decimal_precision(decimal(5, 2), decimal(10, 2), true)]
    #[case::short_to_scaled_decimal(DataType::SHORT, decimal(12, 2), false)]
    #[case::decimal_scale(decimal(5, 2), decimal(8, 4), false)]
    #[case::date_to_timestamp_ntz(DataType::DATE, DataType::TIMESTAMP_NTZ, false)]
    #[case::decimal_narrowing(decimal(10, 2), decimal(8, 2), false)]
    fn partition_columns_allow_only_widenings_whose_values_still_parse(
        #[case] from: DataType,
        #[case] to: DataType,
        #[case] allowed: bool,
    ) {
        let result = validate_partition_column_type_change("p", &from, &to);
        assert_eq!(result.is_ok(), allowed, "{result:?}");
    }

    fn with_history(field: StructField, history: Option<Value>) -> StructField {
        match history {
            Some(history) => field.add_metadata([(
                ColumnMetadataKey::TypeChanges.as_ref(),
                MetadataValue::Other(history),
            )]),
            None => field,
        }
    }

    #[test]
    fn widening_keeps_unmodeled_keys_of_the_existing_history() {
        let history = json!([{ "fromType": "short", "toType": "integer", "tableVersion": 1 }]);
        let current = with_history(StructField::nullable("i", DataType::INTEGER), Some(history));
        let mut field = StructField {
            data_type: DataType::LONG,
            ..current.clone()
        };
        record_type_changes(&current, &mut field, "i", AllowedTypeWidening::Delta).unwrap();
        assert_eq!(
            field.metadata.get(ColumnMetadataKey::TypeChanges.as_ref()),
            Some(&MetadataValue::Other(json!([
                { "fromType": "short", "toType": "integer", "tableVersion": 1 },
                { "fromType": "integer", "toType": "long" }
            ])))
        );
    }

    #[rstest]
    #[case::history_added_to_a_field_without_one(
        None,
        Some(json!([{ "fromType": "short", "toType": "integer" }]))
    )]
    #[case::caller_appends_the_new_change(
        Some(json!([{ "fromType": "short", "toType": "integer" }])),
        Some(json!([
            { "fromType": "short", "toType": "integer" },
            { "fromType": "integer", "toType": "long" }
        ]))
    )]
    fn caller_supplied_history_must_equal_the_current_one(
        #[case] current_history: Option<Value>,
        #[case] supplied_history: Option<Value>,
    ) {
        let current = with_history(
            StructField::nullable("i", DataType::INTEGER),
            current_history,
        );
        let mut field = with_history(StructField::nullable("i", DataType::LONG), supplied_history);
        let error =
            record_type_changes(&current, &mut field, "i", AllowedTypeWidening::Delta).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Cannot change metadata 'delta.typeChanges' of existing field 'i'"),
            "{error}"
        );
    }
}
