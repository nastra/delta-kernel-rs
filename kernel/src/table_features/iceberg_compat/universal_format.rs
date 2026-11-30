//! Checks on `delta.universalFormat.enabledFormats` (UniForm), which depends on the enabled
//! IcebergCompat versions.

use crate::table_configuration::TableConfiguration;
use crate::table_properties::{
    ENABLE_ICEBERG_COMPAT_V2, ENABLE_ICEBERG_COMPAT_V3, UNIVERSAL_FORMAT_ENABLED_FORMATS,
};
use crate::{KernelError, KernelResult};

/// The values `delta.universalFormat.enabledFormats` may list.
const UNIVERSAL_FORMATS: [&str; 2] = ["hudi", "iceberg"];

/// Requires exactly one of `icebergCompatV2` and `icebergCompatV3` to be enabled when
/// `delta.universalFormat.enabledFormats` contains `iceberg`, and at most one whenever the property
/// is set, and rejects values other than `iceberg` and `hudi`.
pub(crate) fn validate_universal_format(table_config: &TableConfiguration) -> KernelResult<()> {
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
    // Matches Java `TableConfig.parseStringSet`: an empty value lists no formats, and trailing
    // empty segments are dropped as by Java `String.split`, so `iceberg,` is valid while
    // `iceberg,,hudi` is not.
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
            "Invalid value for table property '{UNIVERSAL_FORMAT_ENABLED_FORMATS}': 'iceberg'. \
             One of {} must be set to \"true\" to enable iceberg uniform format, and the \
             protocol must support its table feature.",
            compat_keys.join(" or ")
        )));
    }
    if enabled_compat_count > 1 {
        return Err(KernelError::generic(format!(
            "Invalid value for table property '{UNIVERSAL_FORMAT_ENABLED_FORMATS}': 'iceberg'. \
             '{}' cannot be enabled at the same time.",
            compat_keys.join("' and '")
        )));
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
        Some(
            "'iceberg'. One of delta.enableIcebergCompatV2 or delta.enableIcebergCompatV3 must be \
             set to \"true\" to enable iceberg uniform format, and the protocol must support its \
             table feature."
        )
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
