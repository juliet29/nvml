from pathlib import Path

import polars as pl
from loguru import logger
from utils4plans.io import make_dir


def df_to_typst_table(
    df: pl.DataFrame,
    caption: str | None = None,
    label: str | None = None,
    float_precision: int = 2,
) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return f"[{value:.{float_precision}f}]"
        return f"[{value}]"

    header = ", ".join(f"[*{name}*]" for name in df.columns)
    body = ",\n  ".join(", ".join(cell(v) for v in row) for row in df.iter_rows())
    table = (
        f"table(\n  columns: {df.width},\n  table.header({header}),\n  {body},\n)"
    )

    if caption is None and label is None:
        return f"#{table}"

    caption_part = f",\n  caption: [{caption}]" if caption else ""
    label_part = f" <{label}>" if label else ""
    return f"#figure(\n  {table}{caption_part},\n){label_part}\n"


def save_typst_values(values: dict, path: Path) -> Path:
    make_dir(path)

    def render(value) -> str:
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [f"#let {name} = {render(value)}" for name, value in values.items()]
    path.write_text("\n".join(lines) + "\n")
    logger.success(f"Saved {len(lines)} typst values to {path}")
    return path


def save_typst_table(
    df: pl.DataFrame,
    path: Path,
    caption: str | None = None,
    label: str | None = None,
    float_precision: int = 2,
) -> Path:
    make_dir(path)
    text = df_to_typst_table(df, caption, label, float_precision)
    path.write_text(text)
    logger.success(f"Saved typst table to {path}")
    return path
