import unittest

from valve_rankings_provider import (
    ValveRankingEntry,
    enrich_match_with_valve_rankings,
    find_valve_ranking,
    parse_valve_standings_markdown,
)


SAMPLE_STANDINGS = """
### Standings as of 2026_05_04
Standing Points Team Name Roster
1 2081 Vitality apEX, flameZ, mezii, ropz, ZywOo details
2 1885 Natus Vincere Aleksib, b1t, iM, makazze, w0nderful details
45 1276 100 Thieves Ag1l, device, poiii, rain, sirah details
65 1188 AM Altekz, k1to, kyuubii, L00m1, myltsi details
86 1120 PsychoFace abiraju, eightz999, facecrack, PsychoDoctor, slaxejezzz details
"""


class ValveRankingsProviderTests(unittest.TestCase):
    def test_parse_valve_global_standings(self) -> None:
        entries = parse_valve_standings_markdown(
            SAMPLE_STANDINGS,
            source_file="standings_global_2026_05_04.md",
            source_url="https://example.invalid/standings.md",
        )

        self.assertEqual(len(entries), 5)
        self.assertEqual(entries[1].rank, 2)
        self.assertEqual(entries[1].team_name, "Natus Vincere")
        self.assertEqual(entries[1].roster[0], "Aleksib")
        self.assertEqual(entries[1].as_of, "2026-05-04")
        self.assertEqual(entries[2].team_name, "100 Thieves")

    def test_find_valve_ranking_matches_name_or_acronym_exactly(self) -> None:
        entries = [
            ValveRankingEntry(
                rank=65,
                points=1188,
                team_name="AM",
                roster=("Altekz",),
                source_file="standings_global_2026_05_04.md",
                source_url="",
            )
        ]

        self.assertIsNone(find_valve_ranking("AM Gaming", rankings=entries))
        self.assertEqual(find_valve_ranking("AM Gaming", acronym="AM", rankings=entries).rank, 65)

    def test_enrich_match_adds_valve_rank_fields(self) -> None:
        entries = parse_valve_standings_markdown(
            SAMPLE_STANDINGS,
            source_file="standings_global_2026_05_04.md",
            source_url="https://example.invalid/standings.md",
        )

        match = enrich_match_with_valve_rankings(
            {
                "team1": "AM Gaming",
                "team1_acronym": "AM",
                "team2": "PsychoFace",
            },
            rankings=entries,
        )

        self.assertEqual(match["team1_rank"], 65)
        self.assertEqual(match["team1_valve_name"], "AM")
        self.assertEqual(match["team2_rank"], 86)
        self.assertEqual(match["ranking_source"], "valve")


if __name__ == "__main__":
    unittest.main()
