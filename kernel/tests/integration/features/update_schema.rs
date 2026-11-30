//! Integration tests for replacing a table schema with `with_updated_schema`.

use std::collections::HashMap;
use std::sync::Arc;

use delta_kernel::arrow::array::{Array, AsArray as _, Int32Array, StringArray};
use delta_kernel::arrow::datatypes::{Float64Type, Int32Type, Int64Type, Schema as ArrowSchema};
use delta_kernel::arrow::json::ReaderBuilder;
use delta_kernel::arrow::record_batch::RecordBatch;
use delta_kernel::arrow::util::display::array_value_to_string;
use delta_kernel::committer::FileSystemCommitter;
use delta_kernel::engine::arrow_conversion::TryIntoArrow as _;
use delta_kernel::expressions::{ColumnName, Predicate, Scalar, col, column_name, lit};
use delta_kernel::object_store::local::LocalFileSystem;
use delta_kernel::schema::{
    ArrayType, ColumnMetadataKey, DataType, MapType, MetadataValue, SchemaRef, StructField,
    StructType, schema_ref,
};
use delta_kernel::snapshot::Snapshot;
use delta_kernel::table_features::TableFeature;
use delta_kernel::transaction::create_table::create_table;
use delta_kernel::transaction::data_layout::DataLayout;
use delta_kernel::transaction::{UpdateTableOperation, UpdateTableTransactionBuilder};
use delta_kernel::{Engine, KernelError, SnapshotRef};
use rstest::rstest;
use serde_json::json;
use test_utils::delta_kernel_default_engine::DefaultEngine;
use test_utils::delta_kernel_default_engine::executor::tokio::TokioBackgroundExecutor;
use test_utils::{
    add_commit, assert_result_error_with_message, read_scan, test_table_setup, test_table_setup_mt,
    write_batch_to_table,
};
use url::Url;

fn flat_schema() -> SchemaRef {
    schema_ref! {
        not_null "id": INTEGER,
        nullable "name": STRING,
        nullable "zip": STRING,
    }
}

fn nested_schema() -> SchemaRef {
    let tags = ArrayType::new(
        StructType::try_new([
            StructField::nullable("label", DataType::STRING),
            StructField::not_null("weight", DataType::INTEGER),
        ])
        .unwrap(),
        true,
    );
    let address = StructType::try_new([
        StructField::not_null("city", DataType::STRING),
        StructField::nullable("zip", DataType::STRING),
    ])
    .unwrap();
    Arc::new(
        StructType::try_new([
            StructField::not_null("id", DataType::INTEGER),
            StructField::nullable("address", address),
            StructField::nullable("tags", tags),
            StructField::nullable("part", DataType::STRING),
        ])
        .unwrap(),
    )
}

fn create(
    table_path: &str,
    engine: &dyn Engine,
    schema: SchemaRef,
    properties: &[(&str, &str)],
    layout: Option<DataLayout>,
) -> delta_kernel::Result<SnapshotRef> {
    let mut builder = create_table(table_path, schema, "test-engine", true)
        .with_table_properties(properties.to_vec());
    if let Some(layout) = layout {
        builder = builder.with_data_layout(layout);
    }
    Ok(builder
        .build(engine, Box::new(FileSystemCommitter::new()))?
        .commit(engine)?
        .unwrap_post_commit_snapshot())
}

/// Creates a column-mapping (`name` mode) table with `schema` and the additional `properties` in a
/// fresh temporary directory.
fn column_mapping_table(
    schema: SchemaRef,
    properties: &[(&str, &str)],
) -> delta_kernel::Result<(
    tempfile::TempDir,
    String,
    Arc<DefaultEngine<TokioBackgroundExecutor>>,
    SnapshotRef,
)> {
    let (temp_dir, table_path, engine) = test_table_setup()?;
    let properties: Vec<_> = [("delta.columnMapping.mode", "name")]
        .into_iter()
        .chain(properties.iter().copied())
        .collect();
    let snapshot = create(&table_path, engine.as_ref(), schema, &properties, None)?;
    Ok((temp_dir, table_path, engine, snapshot))
}

fn update_schema(
    snapshot: &SnapshotRef,
    engine: &dyn Engine,
    schema: StructType,
) -> delta_kernel::Result<SnapshotRef> {
    Ok(snapshot
        .clone()
        .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
        .with_updated_schema(Arc::new(schema))
        .build(engine, Box::new(FileSystemCommitter::new()))?
        .commit(engine)?
        .unwrap_post_commit_snapshot())
}

/// Asserts that updating `snapshot` to `schema` fails with `expected` and commits nothing.
fn assert_update_rejected(
    snapshot: &SnapshotRef,
    engine: &dyn Engine,
    schema: StructType,
    expected: &str,
) {
    assert_result_error_with_message(update_schema(snapshot, engine, schema), expected);
    assert_nothing_committed(snapshot, engine);
}

/// Asserts that the latest version of the table is still `snapshot`.
fn assert_nothing_committed(snapshot: &SnapshotRef, engine: &dyn Engine) {
    let reloaded = Snapshot::builder_for(snapshot.table_root())
        .build(engine)
        .unwrap();
    assert_eq!(reloaded.version(), snapshot.version());
    assert_eq!(reloaded.schema(), snapshot.schema());
}

fn field(schema: &StructType, name: &str) -> StructField {
    schema.field(name).unwrap().clone()
}

/// Returns the fields of `schema` followed by `added`.
fn appended(schema: &StructType, added: StructField) -> Vec<StructField> {
    schema.fields().cloned().chain([added]).collect()
}

fn with_fields(fields: impl IntoIterator<Item = StructField>) -> StructType {
    StructType::try_new(fields).unwrap()
}

fn physical_name(field: &StructField) -> &MetadataValue {
    field
        .get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName)
        .unwrap()
}

fn max_column_id(snapshot: &Snapshot) -> i64 {
    snapshot
        .table_properties()
        .column_mapping_max_column_id
        .unwrap()
}

/// Asserts that `after` keeps the column-mapping identity of `before`.
fn assert_same_identity(before: &StructField, after: &StructField) {
    assert_eq!(after.column_mapping_id(), before.column_mapping_id());
    assert_eq!(physical_name(after), physical_name(before));
}

#[rstest]
#[tokio::test]
async fn updated_schema_renames_drops_reorders_and_adds_columns_preserving_data(
    #[values("name", "id")] cm_mode: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        flat_schema(),
        &[("delta.columnMapping.mode", cm_mode)],
        None,
    )?;
    let batch = RecordBatch::try_new(
        Arc::new(
            snapshot
                .schema()
                .as_ref()
                .try_into_arrow()
                .map_err(KernelError::from)?,
        ),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(StringArray::from(vec!["z1", "z2"])),
        ],
    )
    .map_err(KernelError::from)?;
    let snapshot = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let old_schema = snapshot.schema();
    let old_max_id = max_column_id(&snapshot);

    let full_name = field(&old_schema, "name")
        .with_name("full_name")
        .add_metadata([("comment", MetadataValue::String("display name".into()))]);
    let mut id = field(&old_schema, "id");
    id.nullable = true;
    let updated = with_fields([
        StructField::nullable("country", DataType::STRING),
        full_name,
        id,
    ]);
    update_schema(&snapshot, engine.as_ref(), updated)?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let schema = reloaded.schema();
    let names: Vec<_> = schema.fields().map(StructField::name).collect();
    assert_eq!(names, ["country", "full_name", "id"]);
    assert_same_identity(&field(&old_schema, "name"), &field(&schema, "full_name"));
    assert_same_identity(&field(&old_schema, "id"), &field(&schema, "id"));
    assert!(field(&schema, "id").is_nullable());
    assert_eq!(
        field(&schema, "full_name").metadata().get("comment"),
        Some(&MetadataValue::String("display name".into()))
    );
    let country = field(&schema, "country");
    assert_eq!(country.column_mapping_id(), Some(old_max_id + 1));
    assert_eq!(max_column_id(&reloaded), old_max_id + 1);

    let scan = reloaded.scan_builder().build()?;
    let batches = read_scan(&scan, engine.clone())?;
    let batch = &batches[0];
    assert_eq!(batches.len(), 1);
    assert_eq!(batch.column(0).null_count(), 2);
    let full_names = batch.column(1).as_string::<i32>();
    assert_eq!(
        full_names.iter().collect::<Vec<_>>(),
        [Some("a"), Some("b")]
    );
    let ids = batch.column(2).as_primitive::<Int32Type>();
    assert_eq!(ids.values(), &[1, 2]);
    Ok(())
}

#[tokio::test]
async fn updated_schema_changes_nested_fields_preserving_identity() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine, snapshot) = column_mapping_table(nested_schema(), &[])?;
    let batch = batch_from_json(
        &snapshot,
        r#"{"id": 1, "address": {"city": "Oslo", "zip": "0150"}, "tags": [{"label": "x", "weight": 3}], "part": "p"}"#,
    );
    let snapshot = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let old_schema = snapshot.schema();
    let old_address = field(&old_schema, "address");
    let DataType::Struct(old_address_type) = old_address.data_type() else {
        panic!("address is a struct");
    };
    let old_tags = field(&old_schema, "tags");
    let DataType::Array(old_tags_type) = old_tags.data_type() else {
        panic!("tags is an array");
    };
    let DataType::Struct(old_tag_type) = old_tags_type.element_type() else {
        panic!("tags holds structs");
    };

    // Drop `address.zip`, rename and relax `address.city`, add `address.street`, and rename and
    // relax `tags.element.weight`.
    let mut town = field(old_address_type, "city").with_name("town");
    town.nullable = true;
    let mut address = old_address.clone();
    address.data_type = with_fields([
        StructField::nullable("street", DataType::STRING),
        town.clone(),
    ])
    .into();
    let mut score = field(old_tag_type, "weight").with_name("score");
    score.nullable = true;
    let mut tags = old_tags.clone();
    tags.data_type = ArrayType::new(
        with_fields([field(old_tag_type, "label"), score.clone()]),
        true,
    )
    .into();
    let updated = with_fields([
        field(&old_schema, "id"),
        tags,
        address,
        field(&old_schema, "part"),
    ]);
    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    assert_eq!(reloaded.schema(), committed.schema());
    let schema = reloaded.schema();
    let city_path = ["address".to_string(), "town".to_string()];
    let new_town = schema.field_at_path(&city_path);
    assert_same_identity(&field(old_address_type, "city"), new_town);
    assert!(new_town.is_nullable());
    let street = schema.field_at_path(&["address".to_string(), "street".to_string()]);
    assert_eq!(
        street.column_mapping_id(),
        Some(max_column_id(&snapshot) + 1)
    );
    let DataType::Array(new_tags) = field(&schema, "tags").data_type().clone() else {
        panic!("tags is an array");
    };
    let DataType::Struct(new_tag) = new_tags.element_type() else {
        panic!("tags holds structs");
    };
    assert_same_identity(&field(old_tag_type, "weight"), &field(new_tag, "score"));
    assert!(field(new_tag, "score").is_nullable());

    // The renamed nested fields still read the values written under their old names.
    let batches = read_scan(&reloaded.scan_builder().build()?, engine.clone())?;
    let batch = &batches[0];
    let tags = batch.column(1).as_list::<i32>().value(0);
    let tag = tags.as_struct();
    assert_eq!(tag.column(0).as_string::<i32>().value(0), "x");
    assert_eq!(tag.column(1).as_primitive::<Int32Type>().value(0), 3);
    let address = batch.column(2).as_struct();
    assert!(address.column(0).is_null(0), "the added street is null");
    assert_eq!(address.column(1).as_string::<i32>().value(0), "Oslo");
    Ok(())
}

/// Decodes `rows` (one JSON object per line) into a batch with the table's Arrow schema.
fn batch_from_json(snapshot: &Snapshot, rows: &str) -> RecordBatch {
    let schema: ArrowSchema = snapshot.schema().as_ref().try_into_arrow().unwrap();
    ReaderBuilder::new(Arc::new(schema))
        .build(std::io::Cursor::new(rows))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
}

#[tokio::test]
async fn updated_schema_drop_keeps_max_column_id() -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let old_schema = snapshot.schema();
    let updated = with_fields([field(&old_schema, "id"), field(&old_schema, "name")]);
    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;

    assert!(!committed.schema().contains("zip"));
    assert_eq!(max_column_id(&committed), max_column_id(&snapshot));
    let (before, after) = (
        snapshot.table_configuration(),
        committed.table_configuration(),
    );
    assert_eq!(
        after.metadata().configuration(),
        before.metadata().configuration()
    );
    assert_eq!(after.protocol(), before.protocol());
    for name in ["id", "name"] {
        assert_eq!(field(&committed.schema(), name), field(&old_schema, name));
    }
    Ok(())
}

#[tokio::test]
async fn updated_schema_rejects_reusing_a_dropped_column_mapping_id() -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let old_schema = snapshot.schema();
    let zip_id = field(&old_schema, "zip").column_mapping_id().unwrap();
    let dropped = update_schema(
        &snapshot,
        engine.as_ref(),
        with_fields([field(&old_schema, "id"), field(&old_schema, "name")]),
    )?;

    let reused = StructField::nullable("zip_again", DataType::STRING).add_metadata([
        ("delta.columnMapping.id", MetadataValue::Number(zip_id)),
        (
            "delta.columnMapping.physicalName",
            MetadataValue::String("col-reused".into()),
        ),
    ]);
    let mut fields: Vec<_> = dropped.schema().fields().cloned().collect();
    fields.push(reused);
    assert_update_rejected(
        &dropped,
        engine.as_ref(),
        with_fields(fields),
        "does not belong to an existing field",
    );
    Ok(())
}

type SchemaEdit = fn(&StructType) -> Vec<StructField>;

#[rstest]
#[case::tighten_nullability(
    |s: &StructType| vec![field(s, "id"), StructField { nullable: false, ..field(s, "name") }, field(s, "zip")],
    "Cannot tighten the nullability of existing field 'name'"
)]
#[case::change_type(
    |s: &StructType| vec![
        field(s, "id"),
        StructField { data_type: DataType::INTEGER, ..field(s, "name") },
        field(s, "zip"),
    ],
    "Cannot change the type of existing field 'name' from string to integer"
)]
#[case::add_non_nullable(
    |s: &StructType| appended(s, StructField::not_null("new", DataType::STRING)),
    "Cannot add non-nullable field 'new'"
)]
#[case::add_struct_with_non_nullable_child(
    |s: &StructType| appended(s, StructField::nullable(
        "new",
        StructType::try_new([StructField::not_null("c", DataType::INTEGER)]).unwrap(),
    )),
    "Cannot add non-nullable field 'c' under 'new'"
)]
#[case::add_array_of_struct_with_non_nullable_child(
    |s: &StructType| appended(s, StructField::nullable(
        "new",
        ArrayType::new(
            StructType::try_new([StructField::not_null("c", DataType::INTEGER)]).unwrap(),
            true,
        ),
    )),
    "Cannot add non-nullable field 'c' under 'new'"
)]
#[case::add_field_with_newline_in_name(
    |s: &StructType| appended(s, StructField::nullable("bad\nname", DataType::STRING)),
    "contains a newline character"
)]
#[case::add_with_default(
    |s: &StructType| appended(s, StructField::nullable("new", DataType::STRING)
            .add_metadata([("CURRENT_DEFAULT", MetadataValue::String("'x'".into()))])),
    "with a default value"
)]
#[case::add_with_generation_expression(
    |s: &StructType| appended(s, StructField::nullable("new", DataType::STRING).add_metadata([(
            "delta.generationExpression",
            MetadataValue::String("upper(name)".into()),
        )])),
    "delta.generationExpression"
)]
#[case::change_existing_default(
    |s: &StructType| vec![
        field(s, "id"),
        field(s, "name").add_metadata([("CURRENT_DEFAULT", MetadataValue::String("'x'".into()))]),
        field(s, "zip"),
    ],
    "Cannot change metadata 'CURRENT_DEFAULT' of existing field 'name'"
)]
#[case::change_protocol_metadata(
    |s: &StructType| vec![
        field(s, "id"),
        field(s, "name").add_metadata([(
            "delta.generationExpression",
            MetadataValue::String("upper(zip)".into()),
        )]),
        field(s, "zip"),
    ],
    "Cannot change metadata 'delta.generationExpression' of existing field 'name'"
)]
#[case::new_field_with_type_change_history(
    |s: &StructType| appended(
        s,
        StructField::nullable("new", DataType::LONG)
            .add_metadata([("delta.typeChanges", MetadataValue::String("[]".into()))]),
    ),
    "Cannot add field 'new' under 'new' with Kernel-managed metadata 'delta.typeChanges'"
)]
#[case::nested_new_field_with_parquet_field_id(
    |s: &StructType| appended(
        s,
        StructField::nullable(
            "s",
            StructType::try_new([StructField::nullable("inner", DataType::INTEGER)
                .add_metadata([("parquet.field.id", MetadataValue::Number(7))])])
            .unwrap(),
        ),
    ),
    "Cannot add field 'inner' under 's' with Kernel-managed metadata 'parquet.field.id'"
)]
#[case::change_physical_name(
    |s: &StructType| vec![
        field(s, "id"),
        field(s, "name").add_metadata([(
            "delta.columnMapping.physicalName",
            MetadataValue::String("col-other".into()),
        )]),
        field(s, "zip"),
    ],
    "inconsistent physical names"
)]
#[case::new_field_with_column_mapping_metadata(
    |s: &StructType| appended(
        s,
        StructField::nullable("new", DataType::STRING).add_metadata([
            ("delta.columnMapping.id", MetadataValue::Number(100)),
            ("delta.columnMapping.physicalName", MetadataValue::String("col-new".into())),
        ]),
    ),
    "does not belong to an existing field"
)]
#[case::new_field_with_physical_name_only(
    |s: &StructType| appended(
        s,
        StructField::nullable("new", DataType::STRING).add_metadata([(
            "delta.columnMapping.physicalName",
            physical_name(&field(s, "zip")).clone(),
        )]),
    ),
    "must carry both"
)]
#[case::incomplete_column_mapping_metadata(
    |s: &StructType| appended(s, StructField::nullable("new", DataType::STRING)
            .add_metadata([("delta.columnMapping.id", MetadataValue::Number(100))])),
    "must carry both"
)]
#[case::duplicate_column_mapping_id(
    |s: &StructType| appended(s, field(s, "zip").with_name("zip_copy")),
    "Duplicate field ID"
)]
#[case::move_into_struct(
    |s: &StructType| vec![
        field(s, "id"),
        field(s, "name"),
        StructField::nullable("wrapper", StructType::try_new([field(s, "zip")]).unwrap()),
    ],
    "Cannot move field from 'zip' to 'wrapper.zip'"
)]
#[case::empty_schema(|_: &StructType| vec![], "must contain at least one column")]
#[case::metadata_column(
    |s: &StructType| appended(s, StructField::create_metadata_column(
            "row_index",
            delta_kernel::schema::MetadataColumnSpec::RowIndex,
        )),
    "metadata column"
)]
#[tokio::test]
async fn updated_schema_rejects_unsupported_changes(
    #[case] edit: SchemaEdit,
    #[case] expected: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let updated = with_fields(edit(&snapshot.schema()));
    assert_update_rejected(&snapshot, engine.as_ref(), updated, expected);
    Ok(())
}

#[tokio::test]
async fn updated_schema_rejects_moving_a_nested_field_to_another_struct() -> delta_kernel::Result<()>
{
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(nested_schema(), &[])?;
    // Move `address.zip` into the struct elements of `tags`.
    let old_schema = snapshot.schema();
    let mut address = field(&old_schema, "address");
    let DataType::Struct(address_type) = address.data_type().clone() else {
        panic!("address is a struct");
    };
    address.data_type = with_fields([field(&address_type, "city")]).into();
    let mut tags = field(&old_schema, "tags");
    let DataType::Array(tags_type) = tags.data_type().clone() else {
        panic!("tags is an array");
    };
    let DataType::Struct(tag_type) = tags_type.element_type() else {
        panic!("tags holds structs");
    };
    tags.data_type = ArrayType::new(
        with_fields(appended(tag_type, field(&address_type, "zip"))),
        true,
    )
    .into();
    let updated = with_fields([
        field(&old_schema, "id"),
        address,
        tags,
        field(&old_schema, "part"),
    ]);
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        updated,
        "Cannot move field from 'address.zip' to 'tags.element.zip'",
    );
    Ok(())
}

#[rstest]
#[case::drop(|s: &StructType| vec![field(s, "id"), field(s, "name")])]
#[case::rename(|s: &StructType| vec![field(s, "id"), field(s, "name"), field(s, "zip").with_name("postal")])]
#[case::add(|s: &StructType| appended(s, StructField::nullable("new", DataType::STRING)))]
#[tokio::test]
async fn updated_schema_requires_column_mapping(
    #[case] edit: SchemaEdit,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(&table_path, engine.as_ref(), flat_schema(), &[], None)?;
    let updated = with_fields(edit(&snapshot.schema()));
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        updated,
        "Updating the table schema requires column mapping",
    );
    Ok(())
}

#[rstest]
#[case::drop(|s: &StructType| vec![field(s, "id"), field(s, "address"), field(s, "tags")])]
#[case::rename(|s: &StructType| vec![
    field(s, "id"),
    field(s, "address"),
    field(s, "tags"),
    field(s, "part").with_name("partition"),
])]
#[case::case_only_rename(|s: &StructType| vec![
    field(s, "id"),
    field(s, "address"),
    field(s, "tags"),
    field(s, "part").with_name("PART"),
])]
// Dropping the partition column and adding a new one with the same name: the new column gets a
// new physical name, so the existing partition values would be orphaned.
#[case::drop_and_readd_with_the_same_name(|s: &StructType| vec![
    field(s, "id"),
    field(s, "address"),
    field(s, "tags"),
    StructField::nullable("part", field(s, "part").data_type().clone()),
])]
#[tokio::test]
async fn updated_schema_rejects_dropping_or_renaming_partition_columns(
    #[case] edit: SchemaEdit,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        nested_schema(),
        &[("delta.columnMapping.mode", "name")],
        Some(DataLayout::partitioned(["part"])),
    )?;
    let updated = with_fields(edit(&snapshot.schema()));
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        updated,
        "Cannot drop or rename partition column 'part'",
    );
    Ok(())
}

#[tokio::test]
async fn updated_schema_rejects_change_data_feed_reserved_names() -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) =
        column_mapping_table(flat_schema(), &[("delta.enableChangeDataFeed", "true")])?;
    let updated = with_fields(appended(
        &snapshot.schema(),
        StructField::nullable("_change_type", DataType::STRING),
    ));
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        updated,
        "is reserved for Change Data Feed",
    );
    Ok(())
}

#[rstest]
#[tokio::test]
async fn updated_schema_adds_variant_and_file_columns(
    #[values(DataType::unshredded_variant(), DataType::file_type())] data_type: DataType,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    // The non-nullable fields inside variant and file values are not table columns.
    let added = StructField::nullable("added", data_type.clone());
    update_schema(
        &snapshot,
        engine.as_ref(),
        with_fields(appended(&snapshot.schema(), added)),
    )?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    assert_eq!(field(&reloaded.schema(), "added").data_type(), &data_type);
    Ok(())
}

#[tokio::test]
async fn updated_schema_changes_only_a_comment() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let schema = snapshot.schema();
    let commented = field(&schema, "name").add_metadata([("comment", "the customer name")]);
    let updated = with_fields([field(&schema, "id"), commented, field(&schema, "zip")]);

    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;

    assert_eq!(committed.version(), snapshot.version() + 1);
    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let name = field(&reloaded.schema(), "name");
    assert_eq!(
        name.metadata().get("comment"),
        Some(&MetadataValue::String("the customer name".to_string()))
    );
    assert_eq!(physical_name(&name), physical_name(&field(&schema, "name")));
    assert_eq!(field(&reloaded.schema(), "id"), field(&schema, "id"));
    assert_eq!(field(&reloaded.schema(), "zip"), field(&schema, "zip"));
    Ok(())
}

#[tokio::test]
async fn updated_schema_renames_and_reorders_fields_in_a_map_value_struct()
-> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let value = StructType::try_new([
        StructField::nullable("a", DataType::INTEGER),
        StructField::nullable("b", DataType::STRING),
    ])?;
    let schema = Arc::new(StructType::try_new([
        StructField::nullable("id", DataType::INTEGER),
        StructField::nullable("m", MapType::new(DataType::STRING, value, true)),
    ])?);
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        schema,
        &[("delta.columnMapping.mode", "name")],
        None,
    )?;
    let map_value_fields = |schema: &StructType| -> Vec<StructField> {
        let DataType::Map(map) = field(schema, "m").data_type().clone() else {
            panic!("m is a map");
        };
        let DataType::Struct(value) = map.value_type().clone() else {
            panic!("the map value is a struct");
        };
        value.fields().cloned().collect()
    };
    let current = map_value_fields(&snapshot.schema());
    // Rename `a` to `alpha` and move it after `b`.
    let renamed_value = StructType::try_new([current[1].clone(), current[0].with_name("alpha")])?;
    let mut m = field(&snapshot.schema(), "m");
    m.data_type = MapType::new(DataType::STRING, renamed_value, true).into();
    let updated = with_fields([field(&snapshot.schema(), "id"), m]);

    update_schema(&snapshot, engine.as_ref(), updated)?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let fields = map_value_fields(&reloaded.schema());
    let names: Vec<_> = fields.iter().map(|field| field.name().as_str()).collect();
    assert_eq!(names, ["b", "alpha"]);
    assert_eq!(fields[0], current[1]);
    assert_eq!(
        fields[1].column_mapping_id(),
        current[0].column_mapping_id()
    );
    assert_eq!(physical_name(&fields[1]), physical_name(&current[0]));
    Ok(())
}

type BuilderEdit = fn(UpdateTableTransactionBuilder, SchemaRef) -> UpdateTableTransactionBuilder;

#[rstest]
#[case::add_then_replace(|b: UpdateTableTransactionBuilder, s: SchemaRef| {
    b.add_column(StructField::nullable("new", DataType::STRING)).with_updated_schema(s)
})]
#[case::replace_then_add(|b: UpdateTableTransactionBuilder, s: SchemaRef| {
    b.with_updated_schema(s).add_column(StructField::nullable("new", DataType::STRING))
})]
#[case::replace_then_add_at(|b: UpdateTableTransactionBuilder, s: SchemaRef| {
    b.with_updated_schema(s)
        .add_column_at(ColumnName::default(), StructField::nullable("new", DataType::STRING))
})]
#[case::replace_then_set_nullable(|b: UpdateTableTransactionBuilder, s: SchemaRef| {
    b.with_updated_schema(s).set_nullable(column_name!("id"))
})]
#[case::conflict_survives_a_later_replace(|b: UpdateTableTransactionBuilder, s: SchemaRef| {
    b.add_column(StructField::nullable("new", DataType::STRING))
        .with_updated_schema(s.clone())
        .with_updated_schema(s)
})]
#[tokio::test]
async fn updated_schema_cannot_be_combined_with_incremental_schema_changes(
    #[case] edit: BuilderEdit,
) -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let builder =
        snapshot
            .clone()
            .update_table(UpdateTableOperation::AlterTable, "test-engine", false);
    let result = edit(builder, snapshot.schema())
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));
    assert_result_error_with_message(result, "with_updated_schema cannot be combined");
    assert_nothing_committed(&snapshot, engine.as_ref());
    Ok(())
}

#[rstest]
#[tokio::test]
async fn incremental_schema_changes_keep_clustering_and_stats_columns(
    #[values("name", "none")] column_mapping_mode: &str,
    #[values("add_top_level", "add_nested", "set_nullable")] operation: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        nested_schema(),
        &[
            ("delta.columnMapping.mode", column_mapping_mode),
            ("delta.dataSkippingStatsColumns", "id,address.city"),
        ],
        Some(DataLayout::Clustered {
            columns: vec![column_name!("address.city")],
        }),
    )?;
    let builder =
        snapshot
            .clone()
            .update_table(UpdateTableOperation::AlterTable, "test-engine", false);
    let builder = match operation {
        "add_top_level" => builder.add_column(StructField::nullable("extra", DataType::STRING)),
        "add_nested" => builder.add_column_at(
            column_name!("address"),
            StructField::nullable("street", DataType::STRING),
        ),
        _ => builder.set_nullable(column_name!("address.city")),
    };
    let committed = builder
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_post_commit_snapshot();
    assert_eq!(committed.version(), snapshot.version() + 1);
    assert_eq!(
        committed
            .reader()
            .get_physical_clustering_columns(engine.as_ref())?,
        snapshot
            .reader()
            .get_physical_clustering_columns(engine.as_ref())?
    );
    Ok(())
}

#[tokio::test]
async fn updated_schema_last_call_wins() -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let old_schema = snapshot.schema();
    let dropped = with_fields([field(&old_schema, "id"), field(&old_schema, "name")]);
    let renamed = with_fields([
        field(&old_schema, "id"),
        field(&old_schema, "name"),
        field(&old_schema, "zip").with_name("postal"),
    ]);
    let committed = snapshot
        .clone()
        .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
        .with_updated_schema(Arc::new(dropped))
        .with_updated_schema(Arc::new(renamed))
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_post_commit_snapshot();
    let names: Vec<_> = committed
        .schema()
        .fields()
        .map(|field| field.name().clone())
        .collect();
    assert_eq!(names, ["id", "name", "postal"]);
    Ok(())
}

#[tokio::test]
async fn updated_schema_derives_required_table_features() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    assert!(
        !snapshot
            .table_configuration()
            .is_feature_supported(&TableFeature::TimestampWithoutTimezone)
    );
    let mut fields: Vec<_> = snapshot.schema().fields().cloned().collect();
    fields.push(StructField::nullable("ts", DataType::TIMESTAMP_NTZ));
    update_schema(&snapshot, engine.as_ref(), with_fields(fields))?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    assert!(
        reloaded
            .table_configuration()
            .is_feature_supported(&TableFeature::TimestampWithoutTimezone)
    );
    assert!(reloaded.schema().contains("ts"));
    Ok(())
}

#[tokio::test]
async fn updated_schema_renames_a_field_to_the_name_of_a_dropped_field() -> delta_kernel::Result<()>
{
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(nested_schema(), &[])?;
    let old_schema = snapshot.schema();
    // Drop `id` and rename the struct `address` to `id`.
    let updated = with_fields([
        field(&old_schema, "address").with_name("id"),
        field(&old_schema, "tags"),
        field(&old_schema, "part"),
    ]);
    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;
    assert_same_identity(
        &field(&old_schema, "address"),
        &field(&committed.schema(), "id"),
    );
    Ok(())
}

#[tokio::test]
async fn updated_schema_rejects_renaming_a_collated_field() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let collated = StructField::nullable("s", DataType::STRING).add_metadata([(
        "__COLLATIONS",
        MetadataValue::Other(serde_json::json!({ "s": "icu.UNICODE_CI" })),
    )]);
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        Arc::new(with_fields([collated])),
        &[("delta.columnMapping.mode", "name")],
        None,
    )?;
    let renamed = with_fields([field(&snapshot.schema(), "s").with_name("t")]);
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        renamed,
        "Renaming field 's' with a collation is not supported",
    );
    Ok(())
}

/// Returns `schema` with the `address` struct holding `fields` instead of its current fields.
fn with_address_fields(
    schema: &StructType,
    fields: impl FnOnce(&StructType) -> Vec<StructField>,
) -> Vec<StructField> {
    let mut address = field(schema, "address");
    let DataType::Struct(address_type) = address.data_type() else {
        panic!("address is a struct");
    };
    address.data_type = with_fields(fields(address_type)).into();
    schema
        .fields()
        .map(|f| {
            if f.name() == "address" {
                address.clone()
            } else {
                f.clone()
            }
        })
        .collect()
}

#[rstest]
#[case::drop(flat_schema(), "id,name", |s: &StructType| vec![field(s, "id"), field(s, "zip")], Some("name"))]
#[case::rename(
    flat_schema(),
    "id,name",
    |s: &StructType| vec![field(s, "id"), field(s, "name").with_name("n"), field(s, "zip")],
    Some("name")
)]
#[case::case_only_rename(
    flat_schema(),
    "id,name",
    |s: &StructType| vec![field(s, "id"), field(s, "name").with_name("Name"), field(s, "zip")],
    Some("name")
)]
#[case::drop_column_listed_in_another_case(
    flat_schema(),
    "id,NAME",
    |s: &StructType| vec![field(s, "id"), field(s, "zip")],
    Some("NAME")
)]
#[case::rename_column_listed_in_another_case(
    flat_schema(),
    "id,NAME",
    |s: &StructType| vec![field(s, "id"), field(s, "name").with_name("label"), field(s, "zip")],
    Some("NAME")
)]
#[case::rename_to_the_listed_spelling(
    flat_schema(),
    "id,NAME",
    |s: &StructType| vec![field(s, "id"), field(s, "name").with_name("NAME"), field(s, "zip")],
    None
)]
#[case::rename_nested_parent(
    nested_schema(),
    "address.city",
    |s: &StructType| s.fields().map(|f| if f.name() == "address" { f.with_name("addr") } else { f.clone() }).collect(),
    Some("address.city")
)]
#[case::rename_nested_leaf(
    nested_schema(),
    "address.city",
    |s: &StructType| with_address_fields(s, |a| vec![field(a, "city").with_name("town"), field(a, "zip")]),
    Some("address.city")
)]
#[case::drop_unlisted_nested_sibling(
    nested_schema(),
    "address.city",
    |s: &StructType| with_address_fields(s, |a| vec![field(a, "city")]),
    None
)]
#[tokio::test]
async fn updated_schema_rejects_dropping_or_renaming_stats_columns(
    #[case] schema: SchemaRef,
    #[case] stats_columns: &str,
    #[case] edit: SchemaEdit,
    #[case] rejected_column: Option<&str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) =
        column_mapping_table(schema, &[("delta.dataSkippingStatsColumns", stats_columns)])?;
    let updated = with_fields(edit(&snapshot.schema()));
    let Some(column) = rejected_column else {
        let committed = update_schema(&snapshot, engine.as_ref(), updated.clone())?;
        assert_eq!(committed.schema().as_ref(), &updated);
        return Ok(());
    };
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        updated,
        &format!(
            "Cannot drop or rename column '{column}': it is listed in \
             delta.dataSkippingStatsColumns"
        ),
    );
    Ok(())
}

// === Type widening ===

const TYPE_WIDENING: (&str, &str) = ("delta.enableTypeWidening", "true");

fn type_changes(field: &StructField) -> Option<&MetadataValue> {
    field.get_config_value(&ColumnMetadataKey::TypeChanges)
}

fn widening_schema() -> SchemaRef {
    let address = StructType::try_new([StructField::nullable("zip", DataType::SHORT)]).unwrap();
    Arc::new(
        StructType::try_new([
            StructField::nullable("i", DataType::INTEGER),
            StructField::nullable("s", DataType::STRING),
            StructField::nullable("scores", ArrayType::new(DataType::INTEGER, true)),
            StructField::nullable("address", address),
        ])
        .unwrap(),
    )
}

#[tokio::test]
async fn updated_schema_widens_types_and_records_type_changes() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        schema_ref! { nullable "i": INTEGER, nullable "s": STRING },
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        None,
    )?;
    let batch = RecordBatch::try_new(
        Arc::new(
            snapshot
                .schema()
                .as_ref()
                .try_into_arrow()
                .map_err(KernelError::from)?,
        ),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["a", "b"])),
        ],
    )
    .map_err(KernelError::from)?;
    let snapshot = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let old_schema = snapshot.schema();
    let widened = with_fields([
        StructField {
            data_type: DataType::LONG,
            ..field(&old_schema, "i")
        },
        field(&old_schema, "s"),
    ]);
    update_schema(&snapshot, engine.as_ref(), widened)?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let i = field(&reloaded.schema(), "i");
    assert_eq!(i.data_type(), &DataType::LONG);
    assert_same_identity(&field(&old_schema, "i"), &i);
    assert_eq!(
        type_changes(&i),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "integer", "toType": "long" }
        ])))
    );
    let batches = read_scan(&reloaded.scan_builder().build()?, engine.clone())?;
    let ids = batches[0].column(0).as_primitive::<Int64Type>();
    assert_eq!(ids.values(), &[1, 2]);
    Ok(())
}

#[tokio::test]
async fn updated_schema_records_nested_and_container_type_changes() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        widening_schema(),
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        None,
    )?;
    let batch = batch_from_json(
        &snapshot,
        r#"{"i": 1, "s": "a", "scores": [1, 2], "address": {"zip": 7}}"#,
    );
    let snapshot = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let old_schema = snapshot.schema();
    let mut address = field(&old_schema, "address");
    let DataType::Struct(address_type) = address.data_type().clone() else {
        panic!("address is a struct");
    };
    address.data_type = with_fields([StructField {
        data_type: DataType::INTEGER,
        ..field(&address_type, "zip")
    }])
    .into();
    let updated = with_fields([
        field(&old_schema, "i"),
        field(&old_schema, "s"),
        StructField {
            data_type: ArrayType::new(DataType::DOUBLE, true).into(),
            ..field(&old_schema, "scores")
        },
        address,
    ]);
    update_schema(&snapshot, engine.as_ref(), updated)?;

    let committed = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let schema = committed.schema();
    assert_eq!(
        type_changes(&field(&schema, "scores")),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "integer", "toType": "double", "fieldPath": "element" }
        ])))
    );
    let zip = schema.field_at_path(&["address".to_string(), "zip".to_string()]);
    assert_eq!(
        type_changes(zip),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "short", "toType": "integer" }
        ])))
    );
    assert_eq!(type_changes(&field(&schema, "address")), None);
    assert_eq!(type_changes(&field(&schema, "i")), None);

    // Values written before the widening read back as the wider types.
    let batches = read_scan(&committed.scan_builder().build()?, engine.clone())?;
    let scores = batches[0].column(2).as_list::<i32>().value(0);
    assert_eq!(scores.as_primitive::<Float64Type>().values(), &[1.0, 2.0]);
    let address = batches[0].column(3).as_struct();
    assert_eq!(address.column(0).as_primitive::<Int32Type>().value(0), 7);
    Ok(())
}

#[tokio::test]
async fn updated_schema_widens_map_keys_and_values() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        Arc::new(StructType::try_new([
            StructField::nullable("id", DataType::INTEGER),
            StructField::nullable("m", MapType::new(DataType::INTEGER, DataType::FLOAT, true)),
        ])?),
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        None,
    )?;
    let batch = batch_from_json(&snapshot, r#"{"id": 1, "m": {"3": 1.5}}"#);
    let snapshot = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let old_schema = snapshot.schema();
    let updated = with_fields([
        field(&old_schema, "id"),
        StructField {
            data_type: MapType::new(DataType::LONG, DataType::DOUBLE, true).into(),
            ..field(&old_schema, "m")
        },
    ]);
    update_schema(&snapshot, engine.as_ref(), updated)?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    assert_eq!(
        type_changes(&field(&reloaded.schema(), "m")),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "integer", "toType": "long", "fieldPath": "key" },
            { "fromType": "float", "toType": "double", "fieldPath": "value" }
        ])))
    );
    let batches = read_scan(&reloaded.scan_builder().build()?, engine.clone())?;
    let entries = batches[0].column(1).as_map().value(0);
    assert_eq!(entries.column(0).as_primitive::<Int64Type>().values(), &[3]);
    assert_eq!(
        entries.column(1).as_primitive::<Float64Type>().values(),
        &[1.5]
    );
    Ok(())
}

#[tokio::test]
async fn updated_schema_keeps_type_change_history_omitted_by_the_caller() -> delta_kernel::Result<()>
{
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        widening_schema(),
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        None,
    )?;
    let widen_i = |schema: &StructType, data_type: DataType, keep_history: bool| {
        let mut i = StructField {
            data_type,
            ..field(schema, "i")
        };
        if !keep_history {
            i.metadata.remove(ColumnMetadataKey::TypeChanges.as_ref());
        }
        let fields = schema.fields().map(|f| {
            if f.name() == "i" {
                i.clone()
            } else {
                f.clone()
            }
        });
        with_fields(fields)
    };
    let first = update_schema(
        &snapshot,
        engine.as_ref(),
        widen_i(&snapshot.schema(), DataType::LONG, true),
    )?;
    let decimal = DataType::decimal(22, 2)?;
    let second = update_schema(
        &first,
        engine.as_ref(),
        widen_i(&first.schema(), decimal, false),
    )?;
    assert_eq!(
        type_changes(&field(&second.schema(), "i")),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "integer", "toType": "long" },
            { "fromType": "long", "toType": "decimal(22,2)" }
        ])))
    );
    // An update that keeps the type and omits the history keeps the history too.
    let i = field(&second.schema(), "i");
    let third = update_schema(
        &second,
        engine.as_ref(),
        widen_i(&second.schema(), i.data_type().clone(), false),
    )?;
    assert_eq!(field(&third.schema(), "i"), i);
    Ok(())
}

#[tokio::test]
async fn updated_schema_widens_again_keeping_the_history() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        schema_ref! { nullable "b": BYTE },
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        None,
    )?;
    let snapshot = write_batch_to_table(
        &snapshot,
        engine.as_ref(),
        batch_from_json(&snapshot, r#"{"b": 1}"#),
        HashMap::new(),
    )
    .await?;
    let widen_b = |snapshot: &Snapshot, data_type: DataType| {
        with_fields(retype(&snapshot.schema(), "b", data_type))
    };
    let snapshot = update_schema(
        &snapshot,
        engine.as_ref(),
        widen_b(&snapshot, DataType::SHORT),
    )?;
    let snapshot = write_batch_to_table(
        &snapshot,
        engine.as_ref(),
        batch_from_json(&snapshot, r#"{"b": 300}"#),
        HashMap::new(),
    )
    .await?;
    // `retype` keeps the field's metadata, so the caller supplies the existing history.
    let snapshot = update_schema(
        &snapshot,
        engine.as_ref(),
        widen_b(&snapshot, DataType::INTEGER),
    )?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    assert_eq!(
        type_changes(&field(&reloaded.schema(), "b")),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "byte", "toType": "short" },
            { "fromType": "short", "toType": "integer" }
        ])))
    );
    assert_eq!(
        field(&reloaded.schema(), "b"),
        field(&snapshot.schema(), "b")
    );
    // Files written as byte and as short both read back as integer.
    let batches = read_scan(&reloaded.scan_builder().build()?, engine.clone())?;
    let mut values: Vec<i32> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .to_vec()
        })
        .collect();
    values.sort();
    assert_eq!(values, [1, 300]);
    Ok(())
}

#[rstest]
#[case::not_enabled(
    false,
    |s: &StructType| retype(s, "i", DataType::LONG),
    "Cannot change the type of existing field 'i' from integer to long: type widening is not \
     enabled on the table"
)]
#[case::narrowing(
    true,
    |s: &StructType| retype(s, "i", DataType::SHORT),
    "Cannot change the type of existing field 'i' from integer to short"
)]
#[case::unsupported_element_change(
    true,
    |s: &StructType| retype(s, "scores", ArrayType::new(DataType::STRING, true).into()),
    "Cannot change the type of existing field 'scores' at 'element' from integer to string"
)]
#[case::container_change(
    true,
    |s: &StructType| retype(s, "scores", DataType::INTEGER),
    "Cannot change the type of existing field 'scores' from array<integer> to integer"
)]
#[case::modified_history(
    true,
    |s: &StructType| {
        s.fields()
            .map(|f| match f.name().as_str() {
                "i" => f.clone().add_metadata([(
                    "delta.typeChanges",
                    MetadataValue::Other(serde_json::json!([
                        { "fromType": "short", "toType": "integer" }
                    ])),
                )]),
                _ => f.clone(),
            })
            .collect()
    },
    "Cannot change metadata 'delta.typeChanges' of existing field 'i'"
)]
#[case::history_on_new_field(
    true,
    |s: &StructType| appended(
        s,
        StructField::nullable("new", DataType::LONG).add_metadata([(
            "delta.typeChanges",
            MetadataValue::Other(serde_json::json!([
                { "fromType": "integer", "toType": "long" }
            ])),
        )]),
    ),
    "Cannot add field 'new' under 'new' with Kernel-managed metadata 'delta.typeChanges'"
)]
#[tokio::test]
async fn updated_schema_rejects_unsupported_type_changes(
    #[case] type_widening: bool,
    #[case] edit: SchemaEdit,
    #[case] expected: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let mut properties = vec![("delta.columnMapping.mode", "name")];
    if type_widening {
        properties.push(TYPE_WIDENING);
    }
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        widening_schema(),
        &properties,
        None,
    )?;
    let updated = with_fields(edit(&snapshot.schema()));
    assert_update_rejected(&snapshot, engine.as_ref(), updated, expected);
    Ok(())
}

/// Returns the fields of `schema` with the type of field `name` replaced by `data_type`.
fn retype(schema: &StructType, name: &str, data_type: DataType) -> Vec<StructField> {
    schema
        .fields()
        .map(|f| match f.name() == name {
            true => StructField {
                data_type: data_type.clone(),
                ..f.clone()
            },
            false => f.clone(),
        })
        .collect()
}

#[rstest]
#[case::integer_to_long(DataType::INTEGER, Scalar::Integer(7), DataType::LONG, Ok("7"))]
#[case::integer_to_double(DataType::INTEGER, Scalar::Integer(7), DataType::DOUBLE, Ok("7.0"))]
#[case::integer_to_decimal_same_scale(
    DataType::INTEGER,
    Scalar::Integer(7),
    DataType::decimal(12, 0).unwrap(),
    Ok("7")
)]
#[case::decimal_precision(
    DataType::decimal(5, 2).unwrap(),
    Scalar::decimal(150, 5, 2).unwrap(),
    DataType::decimal(10, 2).unwrap(),
    Ok("1.50")
)]
#[case::integer_to_decimal(
    DataType::INTEGER,
    Scalar::Integer(7),
    DataType::decimal(12, 2).unwrap(),
    Err("Cannot change the type of partition column 'p' from integer to decimal(12,2)")
)]
#[case::decimal_scale(
    DataType::decimal(5, 2).unwrap(),
    Scalar::decimal(150, 5, 2).unwrap(),
    DataType::decimal(8, 4).unwrap(),
    Err("Cannot change the type of partition column 'p' from decimal(5,2) to decimal(8,4)")
)]
#[case::date_to_timestamp_ntz(
    DataType::DATE,
    Scalar::Date(18000),
    DataType::TIMESTAMP_NTZ,
    Err("Cannot change the type of partition column 'p' from date to timestamp_ntz")
)]
#[tokio::test]
async fn updated_schema_widens_partition_columns_only_when_values_stay_readable(
    #[case] from: DataType,
    #[case] value: Scalar,
    #[case] to: DataType,
    // The partition value read back after the widening, or the rejection message.
    #[case] expected: Result<&str, &str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        Arc::new(with_fields([
            StructField::nullable("i", DataType::INTEGER),
            StructField::nullable("p", from),
        ])),
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        Some(DataLayout::partitioned(["p"])),
    )?;
    let data_schema = schema_ref! { nullable "i": INTEGER };
    let batch = RecordBatch::try_new(
        Arc::new(
            data_schema
                .as_ref()
                .try_into_arrow()
                .map_err(KernelError::from)?,
        ),
        vec![Arc::new(Int32Array::from(vec![1]))],
    )
    .map_err(KernelError::from)?;
    let partition_values = HashMap::from([("p".to_string(), value)]);
    let snapshot =
        write_batch_to_table(&snapshot, engine.as_ref(), batch, partition_values).await?;
    let updated = with_fields(retype(&snapshot.schema(), "p", to.clone()));
    let result = update_schema(&snapshot, engine.as_ref(), updated);
    match expected {
        Err(expected) => {
            assert_result_error_with_message(result, expected);
            assert_nothing_committed(&snapshot, engine.as_ref());
        }
        Ok(expected_value) => {
            let committed = result?;
            let batches = read_scan(&committed.scan_builder().build()?, engine.clone())?;
            let partition = batches[0].column(1);
            assert_eq!(partition.len(), 1);
            assert_eq!(
                partition.data_type(),
                &(&to).try_into_arrow().map_err(KernelError::from)?
            );
            assert_eq!(
                array_value_to_string(partition, 0).map_err(KernelError::from)?,
                expected_value
            );
        }
    }
    Ok(())
}

const ICEBERG_V2_ONLY: Option<&str> = Some("only allow type changes that Iceberg V2 supports");

// The protocol restricts widening while icebergCompatV1 or V2 is supported; the V3 RFC only while
// icebergCompatV3 is enabled, so a table that only supports V3 allows every widening.
#[rstest]
#[case::v2_integer_to_long("icebergCompatV2", "i", DataType::LONG, None)]
#[case::v2_integer_to_double("icebergCompatV2", "i", DataType::DOUBLE, ICEBERG_V2_ONLY)]
#[case::v2_integer_to_decimal(
    "icebergCompatV2",
    "i",
    DataType::decimal(12, 0).unwrap(),
    ICEBERG_V2_ONLY
)]
#[case::v2_array_element_to_long(
    "icebergCompatV2",
    "scores",
    ArrayType::new(DataType::LONG, true).into(),
    None
)]
#[case::v2_array_element_to_double(
    "icebergCompatV2",
    "scores",
    ArrayType::new(DataType::DOUBLE, true).into(),
    ICEBERG_V2_ONLY
)]
#[case::v3_integer_to_double("icebergCompatV3", "i", DataType::DOUBLE, None)]
#[case::v3_integer_to_decimal("icebergCompatV3", "i", DataType::decimal(12, 0).unwrap(), None)]
#[case::v3_array_element_to_double(
    "icebergCompatV3",
    "scores",
    ArrayType::new(DataType::DOUBLE, true).into(),
    None
)]
#[tokio::test]
async fn updated_schema_restricts_widening_while_iceberg_compat_is_supported(
    #[case] compat: &str,
    #[case] column: &str,
    #[case] to: DataType,
    #[case] expected_error: Option<&str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let signal = format!("delta.feature.{compat}");
    let mut properties = vec![
        ("delta.columnMapping.mode", "name"),
        TYPE_WIDENING,
        (signal.as_str(), "supported"),
    ];
    // Kernel requires row tracking whenever icebergCompatV3 is supported.
    if compat == "icebergCompatV3" {
        properties.push(("delta.enableRowTracking", "true"));
    }
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        widening_schema(),
        &properties,
        None,
    )?;
    let updated = with_fields(retype(&snapshot.schema(), column, to));
    let result = update_schema(&snapshot, engine.as_ref(), updated);
    match expected_error {
        Some(expected) => {
            assert_result_error_with_message(result, expected);
            assert_nothing_committed(&snapshot, engine.as_ref());
        }
        None => {
            result?;
        }
    }
    Ok(())
}

fn container_schema() -> SchemaRef {
    let tag = StructType::try_new([StructField::nullable("label", DataType::STRING)]).unwrap();
    Arc::new(
        StructType::try_new([
            StructField::nullable("tags", ArrayType::new(tag, true)),
            StructField::nullable("scores", ArrayType::new(DataType::INTEGER, true)),
            StructField::nullable(
                "attrs",
                MapType::new(DataType::STRING, DataType::INTEGER, true),
            ),
        ])
        .unwrap(),
    )
}

#[rstest]
#[case::array_contains_null_tightened(
    |s: &StructType| {
        let DataType::Array(tags) = field(s, "tags").data_type().clone() else { unreachable!() };
        retype(s, "tags", ArrayType::new(tags.element_type().clone(), false).into())
    },
    "Cannot tighten the nullability of existing field 'tags'"
)]
#[case::map_value_contains_null_tightened(
    |s: &StructType| retype(
        s,
        "attrs",
        MapType::new(DataType::STRING, DataType::INTEGER, false).into(),
    ),
    "Cannot tighten the nullability of existing field 'attrs'"
)]
#[case::array_to_primitive(
    |s: &StructType| retype(s, "tags", DataType::STRING),
    "Cannot change the type of existing field 'tags'"
)]
#[case::array_to_map(
    |s: &StructType| retype(
        s,
        "scores",
        MapType::new(DataType::INTEGER, DataType::INTEGER, true).into(),
    ),
    "Cannot change the type of existing field 'scores'"
)]
#[case::array_element_type(
    |s: &StructType| retype(s, "scores", ArrayType::new(DataType::STRING, true).into()),
    "Cannot change the type of existing field 'scores'"
)]
#[case::map_value_type(
    |s: &StructType| retype(
        s,
        "attrs",
        MapType::new(DataType::STRING, DataType::STRING, true).into(),
    ),
    "Cannot change the type of existing field 'attrs'"
)]
#[tokio::test]
async fn updated_schema_rejects_container_and_type_changes(
    #[case] edit: SchemaEdit,
    #[case] expected: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) =
        column_mapping_table(container_schema(), &[("delta.enableTypeWidening", "true")])?;
    let updated = with_fields(edit(&snapshot.schema()));
    assert_update_rejected(&snapshot, engine.as_ref(), updated, expected);
    Ok(())
}

#[tokio::test]
async fn updated_schema_keeps_type_change_history_through_a_rename() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let history = MetadataValue::Other(serde_json::json!([
        { "fromType": "integer", "toType": "long" }
    ]));
    let widened = StructField::nullable("i", DataType::LONG)
        .add_metadata([("delta.typeChanges", history.clone())]);
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        Arc::new(with_fields([
            widened,
            StructField::nullable("s", DataType::STRING),
        ])),
        &[
            ("delta.columnMapping.mode", "name"),
            ("delta.enableTypeWidening", "true"),
        ],
        None,
    )?;
    let mut i = field(&snapshot.schema(), "i");
    i.metadata.remove("delta.typeChanges");
    let renamed = with_fields([i, field(&snapshot.schema(), "s").with_name("t")]);
    let committed = update_schema(&snapshot, engine.as_ref(), renamed)?;
    assert_eq!(
        field(&committed.schema(), "i").get_config_value(&ColumnMetadataKey::TypeChanges),
        Some(&history)
    );

    let altered = MetadataValue::Other(serde_json::json!([
        { "fromType": "short", "toType": "long" }
    ]));
    let committed_schema = committed.schema();
    let fields = committed_schema.fields().map(|f| match f.name().as_str() {
        "i" => f
            .clone()
            .add_metadata([("delta.typeChanges", altered.clone())]),
        _ => f.clone(),
    });
    assert_update_rejected(
        &committed,
        engine.as_ref(),
        with_fields(fields),
        "Cannot change metadata 'delta.typeChanges' of existing field 'i'",
    );
    Ok(())
}

#[rstest]
#[case::replaced_list_without_the_column(("delta.dataSkippingStatsColumns", "id"), None)]
#[case::unrelated_property(
    ("app.owner", "kernel"),
    Some("Cannot drop or rename column 'name': it is listed in delta.dataSkippingStatsColumns")
)]
#[case::replaced_list_still_naming_the_column(
    ("delta.dataSkippingStatsColumns", "id,name"),
    Some("Cannot drop or rename column 'name': it is listed in delta.dataSkippingStatsColumns")
)]
#[tokio::test]
async fn updated_schema_checks_stats_columns_of_the_final_configuration(
    #[case] property: (&str, &str),
    #[case] expected_error: Option<&str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(
        flat_schema(),
        &[("delta.dataSkippingStatsColumns", "id,name")],
    )?;
    let schema = snapshot.schema();
    let without_name = with_fields([field(&schema, "id"), field(&schema, "zip")]);
    let result = snapshot
        .clone()
        .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
        .with_updated_schema(Arc::new(without_name))
        .with_table_properties_added([property])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))
        .and_then(|txn| txn.commit(engine.as_ref()));
    let Some(expected) = expected_error else {
        let committed = result?.unwrap_post_commit_snapshot();
        assert!(committed.schema().field("name").is_none());
        assert_eq!(
            committed
                .table_configuration()
                .metadata()
                .configuration()
                .get(property.0)
                .map(String::as_str),
            Some(property.1)
        );
        return Ok(());
    };
    assert_result_error_with_message(result, expected);
    assert_nothing_committed(&snapshot, engine.as_ref());
    Ok(())
}

#[tokio::test]
async fn updated_schema_keeps_kernel_maintained_ids_of_retained_fields() -> delta_kernel::Result<()>
{
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(flat_schema(), &[])?;
    let schema = snapshot.schema();
    let name = field(&schema, "name");
    assert!(
        name.get_config_value(&ColumnMetadataKey::ParquetFieldId)
            .is_none()
    );
    // The caller's copy adds a Parquet field id; Kernel keeps the current (absent) one.
    let updated = with_fields([
        field(&schema, "id"),
        name.clone()
            .add_metadata([("parquet.field.id", MetadataValue::Number(999))])
            .with_name("label"),
        field(&schema, "zip"),
    ]);
    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;
    let label = field(&committed.schema(), "label");
    assert!(
        label
            .get_config_value(&ColumnMetadataKey::ParquetFieldId)
            .is_none()
    );
    assert_same_identity(&name, &label);
    Ok(())
}

#[tokio::test]
async fn property_update_without_updated_schema_keeps_the_schema() -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(nested_schema(), &[])?;
    let committed = snapshot
        .clone()
        .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
        .with_table_properties_added([("app.owner", "kernel")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_post_commit_snapshot();
    assert_eq!(committed.version(), snapshot.version() + 1);
    assert_eq!(committed.schema(), snapshot.schema());
    assert_eq!(max_column_id(&committed), max_column_id(&snapshot));
    Ok(())
}

#[rstest]
#[case::not_enabled(None, "type widening is not enabled on the table")]
#[case::enabled_in_the_same_request(
    Some(TYPE_WIDENING),
    "Cannot modify the table property 'delta.enableTypeWidening'"
)]
#[tokio::test]
async fn updated_schema_rejects_widening_without_type_widening_enabled(
    #[case] property: Option<(&str, &str)>,
    #[case] expected: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        schema_ref! { nullable "i": INTEGER },
        &[("delta.columnMapping.mode", "name")],
        None,
    )?;
    let mut widened = field(&snapshot.schema(), "i");
    widened.data_type = DataType::LONG;
    let result = snapshot
        .clone()
        .update_table(UpdateTableOperation::AlterTable, "test-engine", false)
        .with_updated_schema(Arc::new(with_fields([widened])))
        .with_table_properties_added(property)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));
    assert_result_error_with_message(result, expected);
    assert_nothing_committed(&snapshot, engine.as_ref());
    Ok(())
}

#[tokio::test]
async fn updated_schema_records_widening_of_a_struct_field_inside_an_array()
-> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let element = StructType::try_new([StructField::nullable("a", DataType::SHORT)])?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        Arc::new(StructType::try_new([StructField::nullable(
            "arr",
            ArrayType::new(element, true),
        )])?),
        &[("delta.columnMapping.mode", "name"), TYPE_WIDENING],
        None,
    )?;
    let arr = field(&snapshot.schema(), "arr");
    let DataType::Array(array_type) = arr.data_type() else {
        panic!("arr is an array");
    };
    let DataType::Struct(element) = array_type.element_type() else {
        panic!("the element is a struct");
    };
    let widened_element = with_fields([StructField {
        data_type: DataType::INTEGER,
        ..field(element, "a")
    }]);
    let updated = with_fields([StructField {
        data_type: ArrayType::new(widened_element, true).into(),
        ..arr.clone()
    }]);
    update_schema(&snapshot, engine.as_ref(), updated)?;

    let reloaded = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let arr = field(&reloaded.schema(), "arr");
    assert_eq!(type_changes(&arr), None);
    let DataType::Array(array_type) = arr.data_type() else {
        panic!("arr is an array");
    };
    let DataType::Struct(element) = array_type.element_type() else {
        panic!("the element is a struct");
    };
    assert_eq!(
        type_changes(&field(element, "a")),
        Some(&MetadataValue::Other(serde_json::json!([
            { "fromType": "short", "toType": "integer" }
        ])))
    );
    Ok(())
}

/// Writes version 0 of a column-mapping table by hand, with fields `a` (ID 1) and `b` (ID 2) and
/// `configuration` in addition to `delta.columnMapping.mode = name`. This reaches table states
/// that `create_table` does not produce.
async fn write_column_mapping_table(
    table_path: &str,
    writer_features: &[&str],
    configuration: &[(&str, &str)],
) -> delta_kernel::Result<Url> {
    let table_url = Url::from_directory_path(table_path).unwrap();
    let column = |name: &str, id: i64| {
        json!({
            "name": name,
            "type": "long",
            "nullable": true,
            "metadata": {
                "delta.columnMapping.id": id,
                "delta.columnMapping.physicalName": format!("col-{name}"),
            },
        })
    };
    let schema = json!({"type": "struct", "fields": [column("a", 1), column("b", 2)]});
    let mut config = serde_json::Map::new();
    config.insert("delta.columnMapping.mode".into(), json!("name"));
    for (key, value) in configuration {
        config.insert((*key).into(), json!(value));
    }
    let writer_features: Vec<&str> = ["columnMapping"]
        .into_iter()
        .chain(writer_features.iter().copied())
        .collect();
    let protocol = json!({"protocol": {
        "minReaderVersion": 3,
        "minWriterVersion": 7,
        "readerFeatures": ["columnMapping"],
        "writerFeatures": writer_features,
    }});
    let metadata = json!({"metaData": {
        "id": "test-id",
        "format": {"provider": "parquet", "options": {}},
        "schemaString": schema.to_string(),
        "partitionColumns": [],
        "configuration": config,
        "createdTime": 1_700_000_000_000_i64,
    }});
    add_commit(
        table_url.as_str(),
        &LocalFileSystem::new(),
        0,
        format!("{protocol}\n{metadata}\n"),
    )
    .await?;
    Ok(table_url)
}

#[cfg(feature = "check-constraints-in-dev")]
#[rstest]
#[case::drop(|s: &StructType| vec![field(s, "b")])]
#[case::rename(|s: &StructType| vec![field(s, "a").with_name("c"), field(s, "b")])]
#[case::unrelated_add(|s: &StructType| appended(s, StructField::nullable("c", DataType::LONG)))]
#[tokio::test]
async fn updated_schema_is_rejected_on_tables_with_check_constraints(
    #[case] edit: SchemaEdit,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let table_url = write_column_mapping_table(
        &table_path,
        &["checkConstraints"],
        &[
            ("delta.columnMapping.maxColumnId", "2"),
            ("delta.constraints.positive", "a > 0"),
        ],
    )
    .await?;
    let snapshot = Snapshot::builder_for(table_url).build(engine.as_ref())?;
    let updated = with_fields(edit(&snapshot.schema()));
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        updated,
        "Updating the table schema is not supported on tables with CHECK constraints",
    );
    Ok(())
}

#[rstest]
#[case::stale_property(Some("1"), Ok(3))]
#[case::current_property(Some("5"), Ok(6))]
#[case::missing_property(None, Err("delta.columnMapping.maxColumnId is not set"))]
#[case::out_of_range_property(
    Some("2147483648"),
    Err("Table property `delta.columnMapping.maxColumnId`")
)]
#[case::unparsable_property(Some("-5"), Err("delta.columnMapping.maxColumnId is not set"))]
#[tokio::test]
async fn updated_schema_seeds_new_column_ids_from_max_column_id(
    #[case] max_column_id_property: Option<&str>,
    #[case] expected: Result<i64, &str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let configuration: Vec<_> = max_column_id_property
        .map(|id| ("delta.columnMapping.maxColumnId", id))
        .into_iter()
        .collect();
    let table_url = write_column_mapping_table(&table_path, &[], &configuration).await?;
    let snapshot = Snapshot::builder_for(table_url).build(engine.as_ref())?;
    let updated = with_fields(appended(
        &snapshot.schema(),
        StructField::nullable("c", DataType::LONG),
    ));
    let expected_id = match expected {
        Ok(id) => id,
        Err(message) => {
            assert_update_rejected(&snapshot, engine.as_ref(), updated, message);
            return Ok(());
        }
    };
    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;
    let added = field(&committed.schema(), "c");
    assert_eq!(added.column_mapping_id(), Some(expected_id));
    assert_eq!(max_column_id(&committed), expected_id);
    Ok(())
}

/// A table whose `arr` array elements, `sv` map values, and `sk` map keys are `struct<a, b>`.
fn struct_container_schema() -> SchemaRef {
    let inner = || {
        StructType::try_new([
            StructField::nullable("a", DataType::STRING),
            StructField::nullable("b", DataType::STRING),
        ])
        .unwrap()
    };
    Arc::new(with_fields([
        StructField::not_null("id", DataType::INTEGER),
        StructField::nullable("arr", ArrayType::new(inner(), true)),
        StructField::nullable("sv", MapType::new(DataType::STRING, inner(), true)),
        StructField::nullable("sk", MapType::new(inner(), DataType::STRING, true)),
    ]))
}

/// A retained container of `struct_container_schema` whose struct is edited.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Container {
    ArrayElement,
    MapValue,
    MapKey,
}

impl Container {
    fn column(self) -> &'static str {
        match self {
            Container::ArrayElement => "arr",
            Container::MapValue => "sv",
            Container::MapKey => "sk",
        }
    }
}

/// Returns the column of `container` and the struct it holds in `schema`.
fn container_struct(schema: &StructType, container: Container) -> (StructField, StructType) {
    let column = field(schema, container.column());
    let inner = match (container, column.data_type()) {
        (Container::ArrayElement, DataType::Array(array)) => array.element_type().clone(),
        (Container::MapValue, DataType::Map(map)) => map.value_type().clone(),
        (Container::MapKey, DataType::Map(map)) => map.key_type().clone(),
        (_, other) => panic!("unexpected {container:?} column type {other}"),
    };
    let DataType::Struct(inner) = inner else {
        panic!("{container:?} holds structs");
    };
    (column, *inner)
}

/// Returns the fields of `schema` with the struct of `container` replaced by `fields`.
fn with_container_fields(
    schema: &StructType,
    container: Container,
    fields: Vec<StructField>,
) -> Vec<StructField> {
    let mut column = field(schema, container.column());
    let inner = with_fields(fields);
    column.data_type = match (container, column.data_type()) {
        (Container::ArrayElement, DataType::Array(array)) => {
            ArrayType::new(inner, array.contains_null()).into()
        }
        (Container::MapValue, DataType::Map(map)) => {
            MapType::new(map.key_type().clone(), inner, map.value_contains_null()).into()
        }
        (Container::MapKey, DataType::Map(map)) => {
            MapType::new(inner, map.value_type().clone(), map.value_contains_null()).into()
        }
        (_, other) => panic!("unexpected {container:?} column type {other}"),
    };
    schema
        .fields()
        .map(|f| {
            if f.name() == column.name() {
                column.clone()
            } else {
                f.clone()
            }
        })
        .collect()
}

#[rstest]
#[tokio::test]
async fn updated_schema_adds_and_drops_fields_inside_retained_containers(
    #[values(Container::ArrayElement, Container::MapValue, Container::MapKey)] container: Container,
) -> delta_kernel::Result<()> {
    let (_temp_dir, _, engine, snapshot) = column_mapping_table(struct_container_schema(), &[])?;
    // JSON map keys are strings, so `sk` is written as null.
    let batch = batch_from_json(
        &snapshot,
        r#"{"id": 1, "arr": [{"a": "x", "b": "y"}], "sv": {"k": {"a": "x", "b": "y"}}, "sk": null}"#,
    );
    let snapshot = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let schema = snapshot.schema();
    let (_, old_inner) = container_struct(&schema, container);

    let non_nullable = with_fields(with_container_fields(
        &schema,
        container,
        vec![
            field(&old_inner, "a"),
            StructField::not_null("c", DataType::STRING),
        ],
    ));
    assert_update_rejected(
        &snapshot,
        engine.as_ref(),
        non_nullable,
        "Cannot add non-nullable field",
    );

    // Drop `b` and add a nullable `c`.
    let updated = with_fields(with_container_fields(
        &schema,
        container,
        vec![
            field(&old_inner, "a"),
            StructField::nullable("c", DataType::STRING),
        ],
    ));
    let committed = update_schema(&snapshot, engine.as_ref(), updated)?;
    let (_, new_inner) = container_struct(&committed.schema(), container);
    assert_same_identity(&field(&old_inner, "a"), &field(&new_inner, "a"));
    assert!(new_inner.field("b").is_none());
    let new_id = max_column_id(&snapshot) + 1;
    assert_eq!(field(&new_inner, "c").column_mapping_id(), Some(new_id));
    assert_eq!(max_column_id(&committed), new_id);

    // TODO: the Arrow reader fails with "Found unmasked nulls for non-nullable StructArray field"
    // when it fills a field added to a map-key struct of a file written before the change, with
    // `add_column_at` as well, so the map-key case stops before the scan.
    if container == Container::MapKey {
        return Ok(());
    }
    // The file written before the change still reads through the retained field.
    let batches = read_scan(&committed.scan_builder().build()?, engine.clone())?;
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);
    let inner = match container {
        Container::ArrayElement => batch.column(1).as_list::<i32>().value(0),
        _ => batch.column(2).as_map().values().clone(),
    };
    let inner = inner.as_struct();
    assert_eq!(inner.column(0).as_string::<i32>().value(0), "x");
    assert!(inner.column(1).is_null(0), "the added field is null");
    Ok(())
}

#[rstest]
#[tokio::test(flavor = "multi_thread")]
async fn renamed_column_reads_across_versions(
    #[values(false, true)] checkpoint_after_rename: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup_mt()?;
    let snapshot = create(
        &table_path,
        engine.as_ref(),
        flat_schema(),
        &[("delta.columnMapping.mode", "name")],
        None,
    )?;
    let batch = batch_from_json(
        &snapshot,
        r#"{"id": 1, "name": "a", "zip": "z1"}
{"id": 2, "name": "b", "zip": "z2"}"#,
    );
    let written = write_batch_to_table(&snapshot, engine.as_ref(), batch, HashMap::new()).await?;
    let schema = written.schema();
    let renamed = with_fields([
        field(&schema, "id"),
        field(&schema, "name").with_name("label"),
        field(&schema, "zip"),
    ]);
    let committed = update_schema(&written, engine.as_ref(), renamed)?;
    if checkpoint_after_rename {
        committed.checkpoint(engine.as_ref(), None)?;
    }

    // Time travel to the version before the rename sees the old name.
    let before = Snapshot::builder_for(&table_path)
        .at_version(written.version())
        .build(engine.as_ref())?;
    assert!(before.schema().field("name").is_some());
    assert!(before.schema().field("label").is_none());

    // An incremental update from the old snapshot and a fresh load both see the new name.
    let incremental = Snapshot::builder_from(written.clone()).build(engine.as_ref())?;
    let latest = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    for snapshot in [incremental, latest.clone()] {
        assert_eq!(snapshot.version(), committed.version());
        assert_eq!(snapshot.schema(), committed.schema());
        let batches = read_scan(&snapshot.scan_builder().build()?, engine.clone())?;
        let labels: Vec<_> = batches
            .iter()
            .flat_map(|batch| batch.column(1).as_string::<i32>().iter())
            .collect();
        assert_eq!(labels, [Some("a"), Some("b")]);
    }

    // The stats written under the physical name still drive data skipping on the new name. The scan
    // does not filter rows, so the row count tells whether the file was kept.
    for (value, expected_rows) in [("a", 2), ("zzz", 0)] {
        let predicate = Predicate::eq(col!("label"), lit(value));
        let scan = latest
            .clone()
            .scan_builder()
            .with_predicate(Arc::new(predicate))
            .build()?;
        let rows: usize = read_scan(&scan, engine.clone())?
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, expected_rows, "predicate label = {value}");
    }
    Ok(())
}

#[tokio::test]
async fn updated_schema_keeps_kernel_managed_metadata_of_nested_retained_fields()
-> delta_kernel::Result<()> {
    let history = MetadataValue::Other(serde_json::json!([
        { "fromType": "integer", "toType": "long" }
    ]));
    let widened = || {
        StructField::nullable("i", DataType::LONG)
            .add_metadata([("delta.typeChanges", history.clone())])
    };
    let inner = || with_fields([widened(), StructField::nullable("t", DataType::STRING)]);
    let schema = Arc::new(with_fields([
        StructField::nullable("s", inner()),
        StructField::nullable("arr", ArrayType::new(inner(), true)),
    ]));
    let (_temp_dir, _, engine, snapshot) =
        column_mapping_table(schema, &[("delta.enableTypeWidening", "true")])?;

    // The caller drops the nested history and adds a Parquet field id; Kernel restores the former
    // and discards the latter.
    let caller_copy = |inner: &StructType| {
        let mut i = field(inner, "i");
        i.metadata.remove("delta.typeChanges");
        let i = i.add_metadata([("parquet.field.id", MetadataValue::Number(999))]);
        with_fields([i, field(inner, "t").with_name("u")])
    };
    let current = snapshot.schema();
    let mut s = field(&current, "s");
    let DataType::Struct(s_inner) = s.data_type().clone() else {
        panic!("s is a struct");
    };
    s.data_type = caller_copy(&s_inner).into();
    let mut arr = field(&current, "arr");
    let DataType::Array(arr_type) = arr.data_type().clone() else {
        panic!("arr is an array");
    };
    let DataType::Struct(arr_inner) = arr_type.element_type().clone() else {
        panic!("arr holds structs");
    };
    arr.data_type = ArrayType::new(caller_copy(&arr_inner), true).into();
    let committed = update_schema(&snapshot, engine.as_ref(), with_fields([s, arr]))?;

    let schema = committed.schema();
    for path in [["s", "i"], ["arr", "i"]] {
        let i = match path[0] {
            "s" => schema
                .field_at_path(&["s".to_string(), "i".to_string()])
                .clone(),
            _ => {
                let DataType::Array(array) = field(&schema, "arr").data_type().clone() else {
                    panic!("arr is an array");
                };
                let DataType::Struct(element) = array.element_type().clone() else {
                    panic!("arr holds structs");
                };
                field(&element, "i")
            }
        };
        assert_eq!(
            i.get_config_value(&ColumnMetadataKey::TypeChanges),
            Some(&history),
            "{path:?}"
        );
        assert!(
            i.get_config_value(&ColumnMetadataKey::ParquetFieldId)
                .is_none(),
            "{path:?}"
        );
    }
    Ok(())
}

#[cfg(feature = "check-constraints-in-dev")]
#[rstest]
#[case::feature_without_constraints(&[("delta.columnMapping.maxColumnId", "2")], true)]
#[case::add_column_on_a_table_with_constraints(
    &[("delta.columnMapping.maxColumnId", "2"), ("delta.constraints.positive", "a > 0")],
    false
)]
#[tokio::test]
async fn check_constraint_guard_is_limited_to_updated_schema_with_constraints(
    #[case] configuration: &[(&str, &str)],
    #[case] use_updated_schema: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let table_url =
        write_column_mapping_table(&table_path, &["checkConstraints"], configuration).await?;
    let snapshot = Snapshot::builder_for(table_url).build(engine.as_ref())?;
    let added = StructField::nullable("c", DataType::LONG);
    let builder =
        snapshot
            .clone()
            .update_table(UpdateTableOperation::AlterTable, "test-engine", false);
    let builder = if use_updated_schema {
        builder.with_updated_schema(Arc::new(with_fields(appended(&snapshot.schema(), added))))
    } else {
        builder.add_column(added)
    };
    let mut txn = builder.build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?;
    txn.ack_check_constraints();
    let committed = txn.commit(engine.as_ref())?.unwrap_post_commit_snapshot();
    assert!(committed.schema().field("c").is_some());
    Ok(())
}
