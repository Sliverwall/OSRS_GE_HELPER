from datetime import datetime, timezone
import sqlite3
from contextlib import contextmanager
from collections.abc import Iterator

import pandas as pd

import config


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(config.OSRS_GE_DB, timeout=10)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS trade_positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER NOT NULL,
                item_name TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                buy_unit_price INTEGER NOT NULL CHECK (buy_unit_price > 0),
                bought_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trade_sales (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                position_id INTEGER NOT NULL REFERENCES trade_positions(id) ON DELETE CASCADE,
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                unit_price INTEGER NOT NULL CHECK (unit_price > 0),
                sold_at TEXT NOT NULL
            );
            """
        )


def _positive_integer(value: int, field_name: str) -> int:
    if isinstance(value, bool) or int(value) != value or value <= 0:
        raise ValueError(f"{field_name} must be a positive whole number.")
    return int(value)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def add_purchase(item_id: int, item_name: str, quantity: int, unit_price: int) -> int:
    quantity = _positive_integer(quantity, "Quantity")
    unit_price = _positive_integer(unit_price, "Buy unit price")
    if item_id <= 0 or not item_name.strip():
        raise ValueError("Select a valid item.")

    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO trade_positions (item_id, item_name, quantity, buy_unit_price, bought_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (item_id, item_name.strip(), quantity, unit_price, _now_utc()),
        )
        return int(cursor.lastrowid)


def add_sale_fill(position_id: int, quantity: int, unit_price: int) -> int:
    quantity = _positive_integer(quantity, "Sale quantity")
    unit_price = _positive_integer(unit_price, "Sell unit price")

    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        position = connection.execute(
            "SELECT quantity FROM trade_positions WHERE id = ?",
            (position_id,),
        ).fetchone()
        if position is None:
            raise ValueError("The selected buy position no longer exists.")

        sold_quantity = connection.execute(
            "SELECT COALESCE(SUM(quantity), 0) FROM trade_sales WHERE position_id = ?",
            (position_id,),
        ).fetchone()[0]
        remaining_quantity = position[0] - sold_quantity
        if quantity > remaining_quantity:
            raise ValueError(f"Only {remaining_quantity} item(s) remain in this position.")

        cursor = connection.execute(
            """
            INSERT INTO trade_sales (position_id, quantity, unit_price, sold_at)
            VALUES (?, ?, ?, ?)
            """,
            (position_id, quantity, unit_price, _now_utc()),
        )
        return int(cursor.lastrowid)


def _tax_per_item(sell_price: int, item_id: int) -> float:
    tax = min(round(sell_price * config.TAX_RATE), config.TAX_LIMIT)
    if tax < config.TAX_MINIMUM:
        tax = 0
    if item_id == 13190:
        tax += sell_price * 0.1
    return tax


def load_journal() -> tuple[pd.DataFrame, pd.DataFrame]:
    initialize_database()
    with _connect() as connection:
        positions = pd.read_sql_query(
            """
            SELECT
                p.id AS position_id,
                p.item_id,
                p.item_name,
                p.quantity AS bought_quantity,
                p.buy_unit_price,
                p.bought_at,
                COALESCE(SUM(s.quantity), 0) AS sold_quantity,
                COALESCE(SUM(s.quantity * s.unit_price), 0) AS sale_gross_gp
            FROM trade_positions AS p
            LEFT JOIN trade_sales AS s ON s.position_id = p.id
            GROUP BY p.id
            ORDER BY p.bought_at DESC, p.id DESC
            """,
            connection,
        )
        sales = pd.read_sql_query(
            """
            SELECT
                s.id AS sale_id,
                s.position_id,
                p.item_id,
                p.item_name,
                p.buy_unit_price,
                s.quantity,
                s.unit_price AS sell_unit_price,
                s.sold_at
            FROM trade_sales AS s
            JOIN trade_positions AS p ON p.id = s.position_id
            ORDER BY s.sold_at DESC, s.id DESC
            """,
            connection,
        )

    if sales.empty:
        sales["tax_paid_gp"] = pd.Series(dtype="float64")
        sales["realized_profit_gp"] = pd.Series(dtype="float64")
        tax_by_position = pd.Series(dtype="float64")
        profit_by_position = pd.Series(dtype="float64")
    else:
        sales["tax_paid_gp"] = sales.apply(
            lambda row: row["quantity"] * _tax_per_item(
                int(row["sell_unit_price"]), int(row["item_id"])
            ),
            axis=1,
        )
        sales["realized_profit_gp"] = (
            sales["quantity"] * (sales["sell_unit_price"] - sales["buy_unit_price"])
            - sales["tax_paid_gp"]
        )
        tax_by_position = sales.groupby("position_id")["tax_paid_gp"].sum()
        profit_by_position = sales.groupby("position_id")["realized_profit_gp"].sum()

    positions["remaining_quantity"] = positions["bought_quantity"] - positions["sold_quantity"]
    positions["avg_sell_unit_price"] = (
        positions["sale_gross_gp"] / positions["sold_quantity"].where(positions["sold_quantity"] > 0)
    )
    positions["tax_paid_gp"] = positions["position_id"].map(tax_by_position).fillna(0)
    positions["realized_profit_gp"] = positions["position_id"].map(profit_by_position).fillna(0)
    positions["status"] = positions["remaining_quantity"].map(
        lambda quantity: "Closed" if quantity == 0 else "Open"
    )
    return positions, sales
