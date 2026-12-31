"""The Excel file with a student's results."""
from datetime import datetime
import io
import secrets
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
import pandas as pd

LOADED = __import__("os").stat(__file__).st_mtime_ns  # app.py loads this module again when the file changes.

LETTERS = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"  # Without 0, 1, I, L and O, which are easy to confuse.


def new_session_id():
    """A random ID such as TS-7F3K-92QD. It says nothing about the student."""
    parts = ("".join(secrets.choice(LETTERS) for _ in range(4)) for _ in range(2))
    return "-".join(["TS", *parts])


def eastern_time():
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S US Eastern Time (%Z)")


def workbook(sheets):
    """An Excel file with one sheet for each table."""
    book = Workbook()
    book.remove(book.active)
    for title, table in sheets.items():
        sheet = book.create_sheet(title)
        rows = [list(table.columns), *table.astype(object).where(table.notna(), None).values.tolist()]
        for i, row in enumerate(rows, 1):
            for j, value in enumerate(row, 1):
                if hasattr(value, "item"):
                    value = value.item()
                cell = sheet.cell(i, j)
                if isinstance(value, str) or i == 1:
                    cell.value = ILLEGAL_CHARACTERS_RE.sub("", str(value))
                    cell.data_type = "s"  # Text from an uploaded file never becomes a formula.
                    cell.alignment = Alignment(vertical="top", wrap_text=len(str(value)) > 60)
                else:
                    cell.value = value
                    if isinstance(value, float):
                        cell.number_format = "0.00"
                    elif isinstance(value, pd.Timestamp):
                        cell.number_format = "yyyy-mm-dd" if value == value.normalize() else "yyyy-mm-dd hh:mm"
                if i == 1:
                    cell.font = Font(bold=True)
        for cells in sheet.iter_cols():
            longest = max(10 if isinstance(c.value, datetime) else len(str(c.value if c.value is not None else "")) for c in cells)
            sheet.column_dimensions[cells[0].column_letter].width = min(max(longest + 2, 10), 62)
        sheet.freeze_panes = "A2"
    stream = io.BytesIO()
    book.save(stream)
    return stream.getvalue()
