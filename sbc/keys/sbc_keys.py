"""SBC Keys: the program of the author, that makes the keys of SBC.

It keeps two files in ``Documents/SBC Keys``: the secret, which makes
the keys, and the list of the keys. The secret must never be shared,
nor put in the repository.
"""

from __future__ import annotations

import csv
import os
import sys
from datetime import date
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from PySide6.QtCore import QDate, QStandardPaths, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDateEdit,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from sbc.license import (
    License,
    LicenseError,
    make_key,
    new_secret,
    public_part,
    read_key,
)

COLUMNS = (
    *("number", "issued", "name", "email", "computer"),
    *("expires", "key"),
)
_SHOWN = COLUMNS[:-1]
_ENDS = ("No end", "1 year", "Until a date")


class Office:
    """The secret and the list, in one folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.secret_path = folder / "secret-key.pem"
        self.list_path = folder / "licenses.csv"
        self.new = not self.secret_path.exists()
        if self.new and self.list_path.exists():
            # A new secret would make keys that no SBC accepts.
            raise LicenseError(
                f"{self.list_path} is there, but not the secret file "
                f"{self.secret_path.name}. Put it back from your copy."
            )
        if self.new:
            self._write_secret()
        self.secret = serialization.load_pem_private_key(
            self.secret_path.read_bytes(), password=None
        )

    def _write_secret(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        text = new_secret().private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(
            os.open(self.secret_path, flags, 0o600), "wb"
        ) as file:
            file.write(text)

    @property
    def public(self) -> str:
        return public_part(self.secret)

    def rows(self) -> list[dict[str, str]]:
        """Return the keys that were made, oldest first."""
        if not self.list_path.exists():
            return []
        with self.list_path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            return list(csv.DictReader(f))

    def issue(
        self,
        name: str,
        email: str = "",
        computer: str = "",
        expires: date | None = None,
    ) -> dict[str, str]:
        """Make a key and write it in the list."""
        numbers = [int(row["number"]) for row in self.rows()]
        key = make_key(
            self.secret,
            License(
                name=name,
                number=max(numbers, default=0) + 1,
                issued=date.today(),
                expires=expires,
                computer=computer.strip() or None,
            ),
        )
        # Read it as SBC does, before it leaves.
        made = read_key(key, [self.public])
        row = {
            "number": str(made.number),
            "issued": made.issued.isoformat(),
            "name": made.name,
            "email": email.strip(),
            "computer": made.computer or "any",
            "expires": str(made.expires or "never"),
            "key": key,
        }
        new = not self.list_path.exists()
        # Excel needs the mark at the start to read the accents.
        code = "utf-8-sig" if new else "utf-8"
        with self.list_path.open("a", encoding=code, newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        return row


def message(row: dict[str, str]) -> str:
    """Return the text to send with a key."""
    end = row["expires"]
    where = (
        "It works on any computer."
        if row["computer"] == "any"
        else f"It works on the computer {row['computer']}."
    )
    until = "" if end == "never" else f" It works until {end}."
    return (
        f"Hello {row['name']},\n\nHere is your license key for SBC. "
        f"{where}{until}\n\n{row['key']}\n\nIn SBC, open Help > "
        "License, paste the whole key, and press Use this key.\n"
    )


class KeysWindow(QWidget):
    """Make a key, and find an old one."""

    def __init__(self, office: Office) -> None:
        super().__init__()
        self.office = office
        self.row: dict[str, str] | None = None
        self.setWindowTitle("SBC Keys")
        self.resize(860, 680)
        self.name, self.email = QLineEdit(), QLineEdit()
        self.computer = QLineEdit()
        self.computer.setPlaceholderText(
            "ABCD-EFGH, or empty for any computer"
        )
        self.end = QComboBox()
        self.end.addItems(_ENDS)
        self.day = QDateEdit(QDate.currentDate().addYears(1))
        self.day.setCalendarPopup(True)
        self.day.setDisplayFormat("yyyy-MM-dd")
        self.day.setEnabled(False)
        self.end.currentIndexChanged.connect(self._end_changed)
        ends = QHBoxLayout()
        ends.addWidget(self.end)
        ends.addWidget(self.day)
        ends.addStretch()
        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("E-mail", self.email)
        form.addRow("Code of the computer", self.computer)
        form.addRow("Works until", ends)
        make = QPushButton("Make the key")
        make.clicked.connect(self.make)
        self.out = QPlainTextEdit(readOnly=True)
        self.out.setFixedHeight(84)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.copies = [
            self._button("Copy the key", lambda: self.row["key"]),
            self._button(
                "Copy the message", lambda: message(self.row)
            ),
        ]
        line = QHBoxLayout()
        line.addWidget(make)
        for button in self.copies:
            button.setEnabled(False)
            line.addWidget(button)
        line.addStretch()
        self.table = QTableWidget(0, len(_SHOWN))
        self.table.setHorizontalHeaderLabels(
            [name.capitalize() for name in _SHOWN]
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.itemSelectionChanged.connect(self._chosen)
        public = QHBoxLayout()
        text = QLabel(f"Public key: {office.public}")
        text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        public.addWidget(text)
        public.addStretch()
        public.addWidget(
            self._button("Copy the public key", lambda: office.public)
        )
        box = QVBoxLayout(self)
        box.addLayout(form)
        box.addLayout(line)
        box.addWidget(self.out)
        box.addWidget(self.note)
        box.addWidget(QLabel("Keys that you made. Click to see one."))
        box.addWidget(self.table, 1)
        box.addLayout(public)
        box.addWidget(QLabel(f"Folder: {office.folder}"))
        self._fill()

    def _button(self, title: str, text) -> QPushButton:
        button = QPushButton(title)
        button.clicked.connect(
            lambda: QApplication.clipboard().setText(text())
        )
        return button

    def _end_changed(self, chosen: int) -> None:
        self.day.setEnabled(chosen == 2)

    def _until(self) -> date | None:
        if self.end.currentIndex() == 0:
            return None
        if self.end.currentIndex() == 1:
            return QDate.currentDate().addYears(1).toPython()
        return self.day.date().toPython()

    def make(self) -> None:
        """Make a key from what is written."""
        try:
            row = self.office.issue(
                *(self.name.text(), self.email.text()),
                *(self.computer.text(), self._until()),
            )
        except LicenseError as error:
            self.note.setText(str(error))
            return
        except OSError as error:
            self.note.setText(
                "The list was not written, so there is no key. "
                f"Close it if it is open in Excel. ({error})"
            )
            return
        self._fill()
        self._show(row)
        self.note.setText(f"Key {row['number']} is in your list.")
        for box in (self.name, self.email, self.computer):
            box.clear()

    def _show(self, row: dict[str, str]) -> None:
        self.row = row
        self.out.setPlainText(row["key"])
        for button in self.copies:
            button.setEnabled(True)

    def _fill(self) -> None:
        self.found = self.office.rows()[::-1]
        self.table.setRowCount(len(self.found))
        for i, row in enumerate(self.found):
            for j, name in enumerate(_SHOWN):
                self.table.setItem(i, j, QTableWidgetItem(row[name]))

    def _chosen(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.note.clear()
            self._show(self.found[rows[0].row()])


def try_it(folder: Path) -> int:
    """Make one key and a picture, to test the packaged program."""
    window = KeysWindow(Office(folder))
    window.name.setText("Test")
    window.make()
    window.grab().save(str(folder / "window.png"))
    return 0 if window.row else 1


def main() -> int:
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    if sys.argv[1:2] == ["--self-test"]:
        return try_it(Path(sys.argv[2]))
    place = QStandardPaths.StandardLocation.DocumentsLocation
    folder = Path(QStandardPaths.writableLocation(place)) / "SBC Keys"
    try:
        office = Office(folder)
    except (LicenseError, OSError, ValueError) as error:
        QMessageBox.critical(None, "SBC Keys", str(error))
        return 1
    window = KeysWindow(office)
    window.show()
    if office.new:
        QMessageBox.information(
            window,
            "SBC Keys",
            f"Your secret file is now in {folder}.\n\nCopy this "
            "folder to a USB key and keep it. Do not send it: who "
            "has it can make keys. Without it, you can not make more.",
        )
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
