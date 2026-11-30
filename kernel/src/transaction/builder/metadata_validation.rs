//! Write-time validation of the table configuration that CREATE TABLE and metadata updates
//! commit.

use std::collections::HashMap;

use crate::schema::{ColumnMetadataKey, MetadataValue, StructField};
use crate::table_configuration::TableConfiguration;
use crate::table_features::{
    IcebergCompatValidationContext, V2_VALIDATOR, V3_VALIDATOR, validate_iceberg_compat_if_needed,
};
use crate::table_properties::{
    ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3, ENABLE_ROW_TRACKING,
    MATERIALIZED_ROW_COMMIT_VERSION_COLUMN_NAME, MATERIALIZED_ROW_ID_COLUMN_NAME,
    UNIVERSAL_FORMAT_ENABLED_FORMATS,
};
use crate::{KernelError, KernelResult, Result};

/// The values `delta.universalFormat.enabledFormats` may list.
const UNIVERSAL_FORMATS: [&str; 2] = ["hudi", "iceberg"];

/// Validates a table configuration that a transaction commits as Metadata: Kernel must support
/// writing it, and it must pass the IcebergCompat V2 and V3 write checks, the UniForm
/// configuration checks, and the row-tracking column-name checks.
pub(super) fn validate_metadata_for_write(table_config: &TableConfiguration) -> Result<()> {
    table_config.ensure_write_supported()?;
    for validator in [&V2_VALIDATOR, &V3_VALIDATOR] {
        validate_iceberg_compat_if_needed(
            table_config,
            validator,
            IcebergCompatValidationContext::Write,
        )?;
    }
    validate_universal_format(table_config.metadata().configuration())?;
    validate_row_tracking_column_names(table_config)?;
    Ok(())
}

/// Reads a boolean table property case-insensitively, so that a value such as `TRUE` cannot slip
/// past the transition checks.
pub(super) fn is_property_true(configuration: &HashMap<String, String>, key: &str) -> bool {
    configuration
        .get(key)
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
}

/// Requires exactly one of `icebergCompatV2` and `icebergCompatV3` to be enabled when
/// `delta.universalFormat.enabledFormats` contains `iceberg`, and at most one whenever the property
/// is set, and rejects values other than `iceberg` and `hudi`.
fn validate_universal_format(configuration: &HashMap<String, String>) -> KernelResult<()> {
    let Some(value) = configuration.get(UNIVERSAL_FORMAT_ENABLED_FORMATS) else {
        return Ok(());
    };
    // Trailing empty segments are dropped, so `iceberg,` is valid.
    let listed = value.trim_end_matches(',');
    let formats: Vec<&str> = if listed.is_empty() {
        Vec::new()
    } else {
        listed.split(',').map(str::trim).collect()
    };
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
        // A field's physical name is its annotation when present, which column mapping requires,
        // and its name otherwise. Other writers resolve an annotation left over on a table with
        // column mapping disabled too, so the annotation is checked in every mode.
        let conflicts = |field: &StructField| {
            let annotated =
                match field.get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName) {
                    Some(MetadataValue::String(physical_name)) => Some(physical_name),
                    _ => None,
                };
            field.name() == name || annotated == Some(name)
        };
        if schema.fields().any(conflicts) {
            return Err(KernelError::generic(format!(
                "Cannot use column name '{name}' because it is reserved for internal use"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use test_utils::assert_result_error_with_message;

    use super::*;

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
    #[case::uppercase_compat_value("iceberg", &[(ENABLE_ICEBERG_COMPAT_V2, "TRUE")], None)]
    #[case::uppercase_both_compat_versions(
        "iceberg",
        &[(ENABLE_ICEBERG_COMPAT_V2, "TRUE"), (ENABLE_ICEBERG_COMPAT_V3, "True")],
        Some("cannot be enabled at the same time")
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
        let result = validate_universal_format(&configuration);
        match expected_error {
            Some(expected) => assert_result_error_with_message(result, expected),
            None => result.unwrap(),
        }
    }
}
