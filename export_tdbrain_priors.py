"""
Export the current TDBRAIN spatial coordinates and anatomical prior matrices
to readable CSV/Markdown files for manual inspection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from brain_regions import get_region_config
from configs import get_config


WORKSPACE_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export TDBRAIN coords, P, and M_anat")
    parser.add_argument(
        "--pt-path",
        type=str,
        default=str(WORKSPACE_ROOT / "data" / "TDBRAIN" / "processed" / "tdbrain_5band.pt"),
        help="Path to prepared TDBRAIN .pt file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(WORKSPACE_ROOT / "exports" / "tdbrain_priors"),
        help="Directory to write CSV/Markdown exports",
    )
    return parser.parse_args()


def build_coords_df(channel_names: list[str], coords: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "channel": channel_names,
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
        }
    )


def build_matrix_df(
    channel_names: list[str],
    token_names: list[str],
    matrix: np.ndarray,
    value_name: str,
) -> pd.DataFrame:
    df = pd.DataFrame(matrix, columns=token_names)
    df.insert(0, "channel", channel_names)
    assigned = []
    for row in matrix:
        nz = [token_names[i] for i, val in enumerate(row) if abs(float(val)) > 1e-12]
        assigned.append("|".join(nz))
    df[f"{value_name}_nonzero_tokens"] = assigned
    return df


def write_summary_md(
    output_path: Path,
    channel_names: list[str],
    token_names: list[str],
    coords_df: pd.DataFrame,
    p_df: pd.DataFrame,
    m_df: pd.DataFrame,
    lambda_m: float,
    pt_path: Path,
) -> None:
    def df_to_markdown_simple(df: pd.DataFrame) -> str:
        headers = [str(col) for col in df.columns.tolist()]
        rows = df.astype(object).values.tolist()

        def format_cell(value: object) -> str:
            if isinstance(value, float):
                return f"{value:.6f}"
            return str(value)

        header_line = "| " + " | ".join(headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        body_lines = [
            "| " + " | ".join(format_cell(cell) for cell in row) + " |"
            for row in rows
        ]
        return "\n".join([header_line, sep_line] + body_lines)

    lines: list[str] = []
    lines.append("# TDBRAIN Prior Export")
    lines.append("")
    lines.append(f"- Source `.pt`: `{pt_path}`")
    lines.append(f"- Channels: `{len(channel_names)}`")
    lines.append(f"- Tokens: `{len(token_names)}`")
    lines.append(f"- `lambda_m`: `{lambda_m}`")
    lines.append(f"- `P` shape: `{len(channel_names)} x {len(token_names)}`")
    lines.append(f"- `M_anat` shape: `{len(channel_names)} x {len(token_names)}`")
    lines.append("")
    lines.append("## Token Names")
    lines.append("")
    for idx, token_name in enumerate(token_names):
        lines.append(f"- T{idx}: `{token_name}`")
    lines.append("")
    lines.append("## Channel Order")
    lines.append("")
    lines.append(", ".join(f"`{ch}`" for ch in channel_names))
    lines.append("")
    lines.append("## Coords Preview")
    lines.append("")
    lines.append(df_to_markdown_simple(coords_df.head(10)))
    lines.append("")
    lines.append("## P Matrix")
    lines.append("")
    lines.append(df_to_markdown_simple(p_df))
    lines.append("")
    lines.append("## M_anat Matrix")
    lines.append("")
    lines.append(df_to_markdown_simple(m_df))
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    pt_path = Path(args.pt_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = get_config("TDBRAIN")
    data = torch.load(pt_path, map_location="cpu")
    channel_names = list(data["channel_names"])

    coords = data.get("coords", None)
    if coords is None:
        raise ValueError(f"No `coords` found in {pt_path}")
    if isinstance(coords, torch.Tensor):
        coords_np = coords.detach().cpu().numpy()
    else:
        coords_np = np.asarray(coords)

    token_names, P, M_anat = get_region_config(
        "TDBRAIN",
        channel_names,
        cfg.K,
        lambda_m=cfg.lambda_m,
    )
    if isinstance(M_anat, torch.Tensor):
        M_np = M_anat.detach().cpu().numpy()
    else:
        M_np = np.asarray(M_anat)

    coords_df = build_coords_df(channel_names, coords_np)
    p_df = build_matrix_df(channel_names, token_names, np.asarray(P), "P")
    m_df = build_matrix_df(channel_names, token_names, M_np, "M_anat")

    coords_csv = output_dir / "tdbrain_coords.csv"
    p_csv = output_dir / "tdbrain_P.csv"
    m_csv = output_dir / "tdbrain_M_anat.csv"
    summary_md = output_dir / "tdbrain_prior_summary.md"

    coords_df.to_csv(coords_csv, index=False, encoding="utf-8-sig")
    p_df.to_csv(p_csv, index=False, encoding="utf-8-sig")
    m_df.to_csv(m_csv, index=False, encoding="utf-8-sig")
    write_summary_md(
        summary_md,
        channel_names,
        token_names,
        coords_df,
        p_df,
        m_df,
        cfg.lambda_m,
        pt_path,
    )

    print("Exported:")
    print(f"  {coords_csv}")
    print(f"  {p_csv}")
    print(f"  {m_csv}")
    print(f"  {summary_md}")


if __name__ == "__main__":
    main()
