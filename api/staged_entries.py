import json
import os


class StagedEntryReadError(RuntimeError):
    pass


def read_staged_entries(solver_request_id):
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        raise StagedEntryReadError("DATABASE_URL is not configured.")

    try:
        import psycopg

        with psycopg.connect(database_url, connect_timeout=10) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT public.cp_sat_entries_read(%s::UUID)",
                    (solver_request_id,),
                )
                row = cursor.fetchone()
    except Exception as error:
        raise StagedEntryReadError(
            "Failed to read staged schedule entries from PostgreSQL."
        ) from error

    entries = row[0] if row else None
    if isinstance(entries, str):
        try:
            entries = json.loads(entries)
        except json.JSONDecodeError as error:
            raise StagedEntryReadError(
                "PostgreSQL returned invalid staged schedule entries."
            ) from error
    if not isinstance(entries, list):
        raise StagedEntryReadError(
            "PostgreSQL returned invalid staged schedule entries."
        )
    return entries