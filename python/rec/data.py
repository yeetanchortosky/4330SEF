"""Load the MovieLens subset that the pilot trainer uses from results/runs.xlsx."""

from __future__ import annotations

from pathlib import Path

import openpyxl

_XLSX_PATH = Path(__file__).resolve().parents[2] / "results" / "runs.xlsx"

def load_movielens() -> dict:
    """Reconstruct the MovieLens pilot dataset dict from results/runs.xlsx."""
    wb = openpyxl.load_workbook(_XLSX_PATH, read_only=True, data_only=True)
    try:
        source = ""
        genre_names: list[str] = []
        for section, key, value in wb["split_stats"].iter_rows(min_row=2, values_only=True):
            if section == "pilot_meta" and key == "source":
                source = str(value)
            elif section == "pilot_meta" and key == "genres":
                genre_names = [g.strip() for g in str(value).split(",") if g.strip()]

        genre_index = {name: idx for idx, name in enumerate(genre_names)}

        users: list[str] = []
        roles: list[int] = []
        for _u_idx, user_id, role, _label in wb["pilot_users"].iter_rows(min_row=2, values_only=True):
            users.append(str(user_id))
            roles.append(int(role))

        items: list[dict] = []
        for _i_idx, title, genres_str in wb["pilot_items"].iter_rows(min_row=2, values_only=True):
            g_ids = [genre_index[g] for g in str(genres_str).split("|") if g] if genres_str else []
            items.append({"t": str(title), "g": g_ids})

        train: list[list[int]] = []
        test: list[list[int]] = []
        for split_name, u_idx, i_idx, _uid, _title in wb["pilot_edges"].iter_rows(min_row=2, values_only=True):
            pair = [int(u_idx), int(i_idx)]
            if split_name == "train":
                train.append(pair)
            elif split_name == "test":
                test.append(pair)
    finally:
        wb.close()

    return {
        "source": source,
        "genreNames": genre_names,
        "roles": roles,
        "users": users,
        "items": items,
        "train": train,
        "test": test,
    }

DATA = load_movielens()
