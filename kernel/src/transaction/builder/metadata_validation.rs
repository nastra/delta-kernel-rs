//! Write-time validation of the table configuration that CREATE TABLE and metadata updates
//! commit.

use crate::schema::StructField;
use crate::table_configuration::TableConfiguration;
use crate::table_features::{
    ColumnMappingMode, IcebergCompatValidationContext, V2_VALIDATOR, V3_VALIDATOR,
    validate_iceberg_compat_if_needed,
};
use crate::table_properties::{
    ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3,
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
    validate_universal_format(table_config)?;
    validate_row_tracking_column_names(table_config)?;
    Ok(())
}

/// Requires exactly one of `icebergCompatV2` and `icebergCompatV3` to be enabled when
/// `delta.universalFormat.enabledFormats` contains `iceberg`, and at most one whenever the property
/// is set, and rejects values other than `iceberg` and `hudi`.
fn validate_universal_format(table_config: &TableConfiguration) -> KernelResult<()> {
    let Some(value) = table_config
        .metadata()
        .configuration()
        .get(UNIVERSAL_FORMAT_ENABLED_FORMATS)
    else {
        return Ok(());
    };
    validate_universal_format_value(
        value,
        table_config.enabled_iceberg_compat_features().count(),
    )
}

/// Validates an `enabledFormats` value given how many IcebergCompat versions are enabled.
fn validate_universal_format_value(value: &str, enabled_compat_count: usize) -> KernelResult<()> {
    // Trailing empty segments are dropped, so `iceberg,` is valid.
    let formats: Vec<&str> = value
        .trim_end_matches(',')
        .split_terminator(',')
        .map(str::trim)
        .collect();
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
    if iceberg_enabled && enabled_compat_count == 0 {
        return Err(KernelError::generic(format!(
            "Invalid value for table property '{UNIVERSAL_FORMAT_ENABLED_FORMATS}': One of {} \
             must be enabled, with the property set to \"true\" and the table feature \
             supported, to enable iceberg uniform format.",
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
    let row_tracking_enabled = table_config.table_properties().enable_row_tracking == Some(true);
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
        // Other writers resolve a physical-name annotation left over on a table with column
        // mapping disabled too, so the annotation is resolved as in `name` mode.
        let conflicts = |field: &StructField| {
            field.name() == name || field.physical_name(ColumnMappingMode::Name) == name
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
    #[case::iceberg_with_one_compat_version("iceberg", 1, None)]
    #[case::hudi("hudi", 0, None)]
    #[case::empty("", 0, None)]
    #[case::trailing_comma("iceberg,", 1, None)]
    #[case::whitespace_around_formats(" iceberg , hudi ", 1, None)]
    #[case::empty_interior_format("iceberg,,hudi", 1, Some("Each value must be in the set"))]
    #[case::unknown_format(
        "iceberg,delta",
        1,
        Some("Each value must be in the set: [\"hudi\", \"iceberg\"]")
    )]
    #[case::iceberg_without_compat_version(
        "iceberg",
        0,
        Some("must be enabled, with the property set to \"true\" and the table feature supported")
    )]
    #[case::both_compat_versions(
        "iceberg",
        2,
        Some(
            "'delta.enableIcebergCompatV2' and 'delta.enableIcebergCompatV3' cannot be enabled at \
              the same time"
        )
    )]
    #[case::both_compat_versions_without_iceberg(
        "hudi",
        2,
        Some("cannot be enabled at the same time")
    )]
    fn validate_universal_format_value_checks_formats_and_compat_versions(
        #[case] formats: &str,
        #[case] enabled_compat_count: usize,
        #[case] expected_error: Option<&str>,
    ) {
        let result = validate_universal_format_value(formats, enabled_compat_count);
        match expected_error {
            Some(expected) => assert_result_error_with_message(result, expected),
            None => result.unwrap(),
        }
    }
}
