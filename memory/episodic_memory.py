"""Episodic memory — durable, cross-session storage of completed reports in
DynamoDB (LocalStack in dev).

Two tables:

* ``riskforge-reports`` — every completed RiskReport.
  - Base key: ``session_id`` (PK) + ``report_id`` (SK). ``report_id`` is the
    *workflow id*, which makes the write **idempotent**: a Temporal retry of the
    persist activity overwrites the same item instead of creating a duplicate.
  - GSI ``ticker-index``: ``ticker`` (PK) + ``timestamp`` (SK). This is what
    powers "fetch the last N reports for this ticker" — a query the base
    session/timestamp key cannot serve. (Storing the report as a JSON string
    sidesteps DynamoDB's float→Decimal friction; only string keys live at the
    top level.)

* ``riskforge-dlq`` — dead-letter records for workflows that failed terminally,
  capturing the failure reason and last-known state for later triage.

boto3 is synchronous; every call is wrapped in ``asyncio.to_thread`` so it never
blocks the worker's event loop.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import boto3
from botocore.exceptions import ClientError

from api.models import RiskReport
from config import DLQ_TABLE, REPORTS_TABLE, Settings


class EpisodicMemory:
    def __init__(self, settings: Settings) -> None:
        self._ddb = boto3.resource(
            "dynamodb",
            endpoint_url=settings.dynamodb_endpoint,
            region_name=settings.aws_default_region,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
        )
        self._client = self._ddb.meta.client

    # ----------------------------------------------------------------- setup
    def _ensure_tables_sync(self) -> None:
        existing = set(self._client.list_tables().get("TableNames", []))

        if REPORTS_TABLE not in existing:
            self._ddb.create_table(
                TableName=REPORTS_TABLE,
                KeySchema=[
                    {"AttributeName": "session_id", "KeyType": "HASH"},
                    {"AttributeName": "report_id", "KeyType": "RANGE"},
                ],
                AttributeDefinitions=[
                    {"AttributeName": "session_id", "AttributeType": "S"},
                    {"AttributeName": "report_id", "AttributeType": "S"},
                    {"AttributeName": "ticker", "AttributeType": "S"},
                    {"AttributeName": "timestamp", "AttributeType": "S"},
                ],
                GlobalSecondaryIndexes=[
                    {
                        "IndexName": "ticker-index",
                        "KeySchema": [
                            {"AttributeName": "ticker", "KeyType": "HASH"},
                            {"AttributeName": "timestamp", "KeyType": "RANGE"},
                        ],
                        "Projection": {"ProjectionType": "ALL"},
                    }
                ],
                BillingMode="PAY_PER_REQUEST",
            )

        if DLQ_TABLE not in existing:
            self._ddb.create_table(
                TableName=DLQ_TABLE,
                KeySchema=[
                    {"AttributeName": "workflow_id", "KeyType": "HASH"},
                    {"AttributeName": "timestamp", "KeyType": "RANGE"},
                ],
                AttributeDefinitions=[
                    {"AttributeName": "workflow_id", "AttributeType": "S"},
                    {"AttributeName": "timestamp", "AttributeType": "S"},
                ],
                BillingMode="PAY_PER_REQUEST",
            )

        for name in (REPORTS_TABLE, DLQ_TABLE):
            self._client.get_waiter("table_exists").wait(TableName=name)

    async def ensure_tables(self) -> None:
        await asyncio.to_thread(self._ensure_tables_sync)

    # ----------------------------------------------------------------- writes
    def _put_report_sync(self, report: RiskReport, report_id: str) -> None:
        table = self._ddb.Table(REPORTS_TABLE)
        table.put_item(
            Item={
                "session_id": report.session_id or "anonymous",
                "report_id": report_id,
                "ticker": report.ticker,
                "timestamp": report.timestamp or "",
                "report_json": report.model_dump_json(),
            }
        )

    async def put_report(self, report: RiskReport, report_id: str) -> None:
        """Idempotent persist (keyed by ``report_id`` = workflow id)."""
        await asyncio.to_thread(self._put_report_sync, report, report_id)

    def _put_dlq_sync(
        self, workflow_id: str, timestamp: str, reason: str, state: dict[str, Any]
    ) -> None:
        self._ddb.Table(DLQ_TABLE).put_item(
            Item={
                "workflow_id": workflow_id,
                "timestamp": timestamp,
                "reason": reason,
                "state_json": json.dumps(state),
            }
        )

    async def put_dlq(
        self, workflow_id: str, timestamp: str, reason: str, state: dict[str, Any]
    ) -> None:
        await asyncio.to_thread(
            self._put_dlq_sync, workflow_id, timestamp, reason, state
        )

    # ----------------------------------------------------------------- reads
    def _recent_sync(self, ticker: str, limit: int) -> list[RiskReport]:
        try:
            resp = self._ddb.Table(REPORTS_TABLE).query(
                IndexName="ticker-index",
                KeyConditionExpression="ticker = :t",
                ExpressionAttributeValues={":t": ticker},
                ScanIndexForward=False,  # newest first
                Limit=limit,
            )
        except ClientError:
            return []
        out: list[RiskReport] = []
        for item in resp.get("Items", []):
            raw = item.get("report_json")
            if raw:
                out.append(RiskReport.model_validate_json(raw))
        return out

    async def recent_reports(self, ticker: str, limit: int = 3) -> list[RiskReport]:
        """The last ``limit`` reports for ``ticker`` (newest first), used as
        prior context for the risk scorer."""
        return await asyncio.to_thread(self._recent_sync, ticker, limit)

    def _ping_sync(self) -> bool:
        try:
            self._client.list_tables()
            return True
        except Exception:
            return False

    async def ping(self) -> bool:
        return await asyncio.to_thread(self._ping_sync)
