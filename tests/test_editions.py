from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editions import extract_date_ranges, parse_doc_meta, resolve_scope

DOCS = [
    "CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
    "CareHealth_CareSupreme_policy-wording_v2_CHIHLIP25047V022425.pdf",
    "GoDigit_SupremeCare_policy-wording_GODHLGP24055V012324.pdf",
    "NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223.pdf",
    "NivaBupa_ReAssure2.0_policy-wording_v2_NBHHLIP26042V022526.pdf",
    "StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf",
    "IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
]
METAS = [parse_doc_meta(d) for d in DOCS]


def product_docs(text: str) -> set[str]:
    scope = resolve_scope(text, METAS)
    return {d for d in (scope.allowed_docs or set()) if not d.startswith("IRDAI")}


class EditionTests(unittest.TestCase):
    def test_uin_parsing(self) -> None:
        meta = parse_doc_meta(DOCS[3])
        self.assertEqual((meta.version, meta.fy_start), (1, 2022))

    def test_edition_by_purchase_date(self) -> None:
        self.assertEqual(len(product_docs("ReAssure 2.0 bought June 2023")), 1)
        self.assertIn("v1", next(iter(product_docs("ReAssure 2.0 bought June 2023"))))
        self.assertIn("v2", next(iter(product_docs("ReAssure 2.0 renewed 15/05/2025"))))

    def test_no_date_keeps_both_editions(self) -> None:
        self.assertEqual(len(product_docs("Care Supreme room rent?")), 2)

    def test_similar_product_names_do_not_collide(self) -> None:
        self.assertIn("StarHealth_Assure", next(iter(product_docs("Star Health Assure room"))))
        self.assertIn("ReAssure", next(iter(product_docs("Niva Bupa ReAssure"))))
        self.assertIn("GoDigit", next(iter(product_docs("Digit Supreme Care"))))

    def test_no_product_means_all_documents(self) -> None:
        self.assertIsNone(resolve_scope("cashless approval time?", METAS).allowed_docs)

    def test_dates(self) -> None:
        self.assertEqual(extract_date_ranges("on 15/05/2025")[0][0], date(2025, 5, 15))
        self.assertEqual(extract_date_ranges("market 2023")[0], (date(2023, 1, 1), date(2023, 12, 31)))


if __name__ == "__main__":
    unittest.main()
