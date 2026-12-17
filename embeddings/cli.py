import functools
import json
import logging
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import click
import jsonlines
import smart_open
from timdex_dataset_api import DatasetEmbedding, TIMDEXDataset

from embeddings.config import configure_logger, configure_sentry
from embeddings.models.base import Embedding
from embeddings.models.registry import get_model_class
from embeddings.strategies.processor import create_embedding_inputs
from embeddings.strategies.registry import STRATEGY_REGISTRY

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from embeddings.models.base import BaseEmbeddingModel


@click.group("embeddings")
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Pass to log at debug level instead of info",
)
@click.pass_context
def main(
    ctx: click.Context,
    *,
    verbose: bool,
) -> None:
    ctx.ensure_object(dict)
    ctx.obj["start_time"] = time.perf_counter()

    root_logger = logging.getLogger()
    logger.info(configure_logger(root_logger, verbose=verbose))
    logger.info(configure_sentry())
    logger.info("Running process")

    def _log_command_elapsed_time() -> None:
        elapsed_time = time.perf_counter() - ctx.obj["start_time"]
        logger.info(
            "Total time to complete process: %s", str(timedelta(seconds=elapsed_time))
        )

    ctx.call_on_close(_log_command_elapsed_time)


def model_required(f: Callable) -> Callable:
    """Middleware decorator for commands that require an embedding model.

    This decorator adds two CLI options:
    - "--model-uri": defaults to environment variable "TE_MODEL_URI"
    - "--model-path": defaults to environment variable "TE_MODEL_PATH"

    The decorator intercepts these parameters, uses the model URI to identify and
    instantiate the appropriate embedding model class with the provided model path,
    and stores the model instance in the Click context at ctx.obj["model"].

    Both model_uri and model_path parameters are consumed by the decorator and not
    passed to the decorated command function.
    """

    @click.option(
        "--model-uri",
        envvar="TE_MODEL_URI",
        required=True,
        help=(
            "HuggingFace model URI (e.g., 'org/model-name'). "
            "Defaults to env var TE_MODEL_URI if set."
        ),
    )
    @click.option(
        "--model-path",
        required=True,
        envvar="TE_MODEL_PATH",
        type=click.Path(path_type=Path),
        help=(
            "Path where the model will be downloaded to and loaded from, "
            "e.g. '/path/to/model'. Defaults to env var TE_MODEL_PATH if set."
        ),
    )
    @functools.wraps(f)
    def wrapper(*args: tuple, **kwargs: dict[str, str | Path]) -> Callable:
        # early exit if --help passed
        if "help" in kwargs:
            return f(*args, **kwargs)  # pragma: nocover

        # pop "model_uri" and "model_path" from CLI args
        model_uri: str = str(kwargs.pop("model_uri"))
        model_path: str | Path = str(kwargs.pop("model_path"))

        # initialize embedding class
        model_class = get_model_class(str(model_uri))
        model: BaseEmbeddingModel = model_class(model_path)
        logger.info(
            f"Embedding class '{model.__class__.__name__}' "
            f"initialized from model URI '{model_uri}'."
        )

        # save embedding class instance to Context
        ctx: click.Context = args[0]  # type: ignore[assignment]
        ctx.obj["model"] = model

        return f(*args, **kwargs)

    return wrapper


@main.command()
def ping() -> None:
    """Emit 'pong' to debug logs and stdout."""
    logger.debug("pong")
    click.echo("pong")


@main.command()
@click.pass_context
@model_required
def download_model(
    ctx: click.Context,
) -> None:
    """Download a model from HuggingFace and save locally."""
    model: BaseEmbeddingModel = ctx.obj["model"]

    logger.info(f"Downloading model: {model.model_uri}")
    result_path = model.download()

    message = f"Model downloaded and saved to: {result_path}"
    logger.info(message)
    click.echo(result_path)


@main.command()
@click.pass_context
@model_required
def test_model_load(ctx: click.Context) -> None:
    """Test loading of embedding class and local model based on env vars.

    In a deployed context, the following env vars are expected:
        - TE_MODEL_URI
        - TE_MODEL_PATH

    With these set, the embedding class should be registered successfully and initialized,
    and the model loaded from a local copy.

    This CLI command is NOT used during normal workflows.  This is used primary
    during development and after model downloading/loading changes to ensure the model
    loads correctly.
    """
    model: BaseEmbeddingModel = ctx.obj["model"]
    model.load()
    click.echo("OK")


@main.command()
@click.pass_context
@model_required
@click.option(
    "--dataset-location",
    required=False,
    type=click.Path(),
    help="TIMDEX dataset location, e.g. 's3://timdex/dataset', to read records from.",
)
@click.option(
    "--run-id",
    required=False,
    type=str,
    help="TIMDEX ETL run id. Mutually exclusive with --source.",
)
@click.option(
    "--source",
    required=False,
    type=str,
    help=(
        "Retrieve current records from a TIMDEX source. Mutually exclusive with --run-id."
    ),
)
@click.option(
    "--run-record-offset",
    required=False,
    type=int,
    default=0,
    help="TIMDEX ETL run record offset to start from, default = 0.",
)
@click.option(
    "--record-limit",
    required=False,
    type=int,
    default=None,
    help="Limit number of records after --run-record-offset, default = None (unlimited).",
)
@click.option(
    "--input-jsonl",
    required=False,
    type=str,
    default=None,
    help=(
        "Optional filepath to JSONLines file containing "
        "TIMDEX records to create embeddings from."
    ),
)
@click.option(
    "--strategy",
    type=click.Choice(list(STRATEGY_REGISTRY.keys())),
    required=True,
    multiple=True,
    help=(
        "Pre-embedding record transformation strategy. "
        "Repeatable to apply multiple strategies."
    ),
)
@click.option(
    "--output-jsonl",
    required=False,
    type=str,
    default=None,
    help="Optionally write embeddings to local JSONLines file (primarily for testing).",
)
@click.option(
    "--batch-size",
    required=False,
    type=int,
    default=100,
    envvar="EMBEDDING_BATCH_SIZE",
    help=(
        "Number of embeddings to process per batch. Defaults to env var "
        "EMBEDDING_BATCH_SIZE if set."
    ),
)
def create_embeddings(
    ctx: click.Context,
    *,
    dataset_location: str | None,
    run_id: str | None,
    source: str | None,
    run_record_offset: int,
    record_limit: int | None,
    input_jsonl: str | None,
    strategy: list[str],
    output_jsonl: str | None,
    batch_size: int,
) -> None:
    """Create embeddings for TIMDEX records."""
    model: BaseEmbeddingModel = ctx.obj["model"]
    model.load()
    timdex_dataset: TIMDEXDataset | None = None

    # JSONLines input (primarily for testing)
    if input_jsonl:
        with (
            smart_open.open(input_jsonl, "r") as file_obj,  # type: ignore[no-untyped-call]
            jsonlines.Reader(file_obj) as reader,
        ):
            timdex_records = iter(list(reader))

    # default: read from TIMDEX dataset
    else:
        if not dataset_location:
            raise click.UsageError(
                "'--dataset-location' is required when reading input records from "
                "the TIMDEX dataset."
            )

        if run_id and source:
            raise click.UsageError("Use either '--run-id' or '--source', not both.")
        if not run_id and not source:
            raise click.UsageError(
                "One of '--run-id' or '--source' is required when reading "
                "input records from the TIMDEX dataset."
            )

        timdex_dataset = TIMDEXDataset(dataset_location)

        # get ETL run records
        if run_id:
            timdex_records = timdex_dataset.records.read_dicts_iter(
                table="records",
                columns=[
                    "timdex_record_id",
                    "run_id",
                    "run_record_offset",
                    "transformed_record",
                ],
                run_id=run_id,
                where=f"run_record_offset >= {run_record_offset}",
                limit=record_limit,
                action="index",
            )

        # get current records for a source
        else:
            timdex_records = timdex_dataset.records.read_dicts_iter(
                table="current_records",
                columns=[
                    "timdex_record_id",
                    "run_id",
                    "run_record_offset",
                    "transformed_record",
                ],
                source=source,
                where=f"run_record_offset >= {run_record_offset}",
                limit=record_limit,
                action="index",
            )

    # create an iterator of EmbeddingInputs applying all requested strategies
    embedding_inputs = create_embedding_inputs(timdex_records, list(strategy))

    # create embeddings via the embedding model
    embeddings = model.create_embeddings(embedding_inputs, batch_size=batch_size)

    # JSONLines output (primarily for testing)
    if output_jsonl:
        with (
            smart_open.open(output_jsonl, "w") as s3_file,  # type: ignore[no-untyped-call]
            jsonlines.Writer(
                s3_file,
                dumps=lambda obj: json.dumps(obj, default=str),
            ) as writer,
        ):
            for embedding in embeddings:
                writer.write(embedding.to_dict())
        logger.info(f"Embeddings written to JSONLines file: {output_jsonl}")

    # default: write to TIMDEX dataset
    elif timdex_dataset:
        timdex_dataset.embeddings.write(_dataset_embedding_iter(embeddings))
        logger.info("Embeddings written to TIMDEX dataset.")

    else:
        logger.warning("No output destination specified for embeddings")

    logger.info("Embeddings creation complete.")


def _dataset_embedding_iter(
    embeddings: Iterator[Embedding],
) -> Iterator[DatasetEmbedding]:
    """Yield DatasetEmbedding objects from model embeddings."""
    for embedding in embeddings:
        yield DatasetEmbedding(
            timdex_record_id=embedding.timdex_record_id,
            run_id=embedding.run_id,
            run_record_offset=embedding.run_record_offset,
            embedding_model=embedding.model_uri,
            embedding_strategy=embedding.embedding_strategy,
            embedding_vector=embedding.embedding_vector,
            embedding_object=json.dumps(embedding.embedding_token_weights).encode(),
            embedding_timestamp=embedding.embedding_timestamp.isoformat(),
        )
