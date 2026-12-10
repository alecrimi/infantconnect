"""Anatomical tract selection based on the atlas T_*.mrml files."""
import re
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup, QLabel, QRadioButton, QScrollArea, QVBoxLayout, QWidget,
)

ALL_TRACTS = "ALL"

# Category -> {code in the file name (T_<code>.mrml): readable name}
CATEGORIES = {
    "Association": {
        "AF": "Arcuate fasciculus", "CB": "Cingulum bundle",
        "EC": "External capsule", "EmC": "Extreme capsule",
        "ILF": "Inferior longitudinal fasciculus",
        "IOFF": "Inferior occipito-frontal fasciculus",
        "MdLF": "Middle longitudinal fasciculus",
        "SLF-I": "Superior longitudinal fasciculus I",
        "SLF-II": "Superior longitudinal fasciculus II",
        "SLF-III": "Superior longitudinal fasciculus III",
        "UF": "Uncinate fasciculus",
    },
    "Commissural": {
        f"CC{i}": f"Corpus callosum, segment {i}" for i in range(1, 8)
    },
    "Projection": {
        "CST": "Corticospinal tract", "CR-F": "Corona radiata, frontal",
        "CR-P": "Corona radiata, parietal",
        "PLIC": "Posterior limb of internal capsule",
        "SF": "Striato-frontal", "SO": "Striato-occipital",
        "SP": "Striato-parietal", "TF": "Thalamo-frontal",
        "TO": "Thalamo-occipital", "TP": "Thalamo-parietal",
        "TT": "Thalamo-temporal",
    },
    "Cerebellar": {
        "CPC": "Cortico-ponto-cerebellar",
        "ICP": "Inferior cerebellar peduncle",
        "MCP": "Middle cerebellar peduncle",
        "Intra-CBLM-I&P": "Intracerebellar input and Purkinje",
        "Intra-CBLM-PaT": "Intracerebellar parallel tract",
    },
    "Superficial (U-fibers)": {
        "Sup-F": "Frontal", "Sup-FP": "Fronto-parietal",
        "Sup-O": "Occipital", "Sup-OT": "Occipito-temporal",
        "Sup-P": "Parietal", "Sup-PO": "Parieto-occipital",
        "Sup-PT": "Parieto-temporal", "Sup-T": "Temporal",
    },
}

_CLUSTER_RE = re.compile(r"cluster_\d+\.vtp", re.IGNORECASE)


def read_tract_groups(tract_dir):
    """Return {code: set of cluster file names} from every T_*.mrml file."""
    groups = {}
    for path in sorted(Path(tract_dir).rglob("T_*.mrml")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        clusters = {name.lower() for name in _CLUSTER_RE.findall(text)}
        if clusters:
            groups[path.stem[2:]] = clusters
    return groups


def tract_label(code):
    if code == ALL_TRACTS:
        return "All tracts"
    for names in CATEGORIES.values():
        if code in names:
            return f"{names[code]} ({code})"
    return code


class TractSelectorPanel(QScrollArea):
    """Scrollable radio-button list of anatomical tracts."""

    tractSelected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFixedWidth(330)
        self.selected = ALL_TRACTS
        self._codes = None

    def set_tracts(self, codes):
        codes = sorted(codes)
        if codes == self._codes:
            return
        self._codes = codes
        if self.selected not in codes:
            self.selected = ALL_TRACTS

        content = QWidget()
        layout = QVBoxLayout(content)
        group = QButtonGroup(content)

        def add_button(code):
            # "&" must be doubled, otherwise Qt treats it as a shortcut marker.
            button = QRadioButton(tract_label(code).replace("&", "&&"))
            button.setChecked(code == self.selected)
            button.toggled.connect(
                lambda on, c=code: self._on_toggled(on, c)
            )
            group.addButton(button)
            layout.addWidget(button)

        add_button(ALL_TRACTS)
        remaining = set(codes)
        sections = [(title, [c for c in names if c in remaining])
                    for title, names in CATEGORIES.items()]
        known = {c for _, members in sections for c in members}
        sections.append(("Other", sorted(remaining - known)))

        for title, members in sections:
            if not members:
                continue
            header = QLabel(title)
            header.setStyleSheet("font-weight: bold; margin-top: 8px;")
            layout.addWidget(header)
            for code in members:
                add_button(code)

        layout.addStretch(1)
        self.setWidget(content)

    def _on_toggled(self, on, code):
        if on:
            self.selected = code
            self.tractSelected.emit(code)
