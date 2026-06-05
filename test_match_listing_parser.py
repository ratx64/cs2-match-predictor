import unittest
from datetime import date

from bs4 import BeautifulSoup

from data_fetcher import HLTVDataFetcher, _browser_proxy_options, _is_cloudflare_block


class MatchListingParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fetcher = HLTVDataFetcher()

    def test_promotes_match_anchor_to_row_context(self) -> None:
        soup = BeautifulSoup(
            """
            <div class="match-row">
              <a href="/events/777/blast-open-rotterdam-2026">BLAST Open Rotterdam 2026</a>
              <div class="teams">
                <a href="/team/666/falcons">Falcons</a>
                <a href="/team/667/nrg">NRG</a>
              </div>
              <a href="/matches/12345/falcons-vs-nrg">11:00 bo3 Falcons NRG</a>
            </div>
            """,
            "html.parser",
        )
        node = self.fetcher._match_listing_nodes(soup)[0]
        context = self.fetcher._listing_context_node(node)

        self.assertEqual(self.fetcher._listing_event_name(context), "BLAST Open Rotterdam 2026")
        self.assertEqual(self.fetcher._listing_team_names(context), ["Falcons", "NRG"])
        self.assertEqual(self.fetcher._match_team_ids(context), (666, 667))
        self.assertEqual(self.fetcher._extract_match_time(context), ("11:00", None))
        self.assertEqual(self.fetcher._listing_star_rating(context, "BLAST Open Rotterdam 2026"), 3)

    def test_splits_combined_team_text_with_multiword_right_side(self) -> None:
        soup = BeautifulSoup(
            """
            <div class="match-row">
              <a href="/events/555/cct-season-3-europe-series-19-closed-qualifier">
                CCT Season 3 Europe Series 19 Closed Qualifier
              </a>
              <a href="/matches/23456/ex-ruby-vs-the-last-resort">
                10:00 bo3 ex-RUBY The Last Resort
              </a>
            </div>
            """,
            "html.parser",
        )
        node = self.fetcher._match_listing_nodes(soup)[0]
        context = self.fetcher._listing_context_node(node)

        self.assertEqual(
            self.fetcher._listing_team_names(context),
            ["ex-RUBY", "The Last Resort"],
        )
        self.assertEqual(
            self.fetcher._listing_star_rating(
                context, "CCT Season 3 Europe Series 19 Closed Qualifier"
            ),
            1,
        )

    def test_splits_combined_team_text_with_multiword_left_side(self) -> None:
        soup = BeautifulSoup(
            """
            <div class="match-row">
              <a href="/events/444/blast-open-rotterdam-2026">BLAST Open Rotterdam 2026</a>
              <a href="/matches/34567/natus-vincere-vs-b8">
                13:30 bo3 Natus Vincere B8
              </a>
            </div>
            """,
            "html.parser",
        )
        node = self.fetcher._match_listing_nodes(soup)[0]
        context = self.fetcher._listing_context_node(node)

        self.assertEqual(
            self.fetcher._listing_team_names(context),
            ["Natus Vincere", "B8"],
        )

    def test_reads_listing_day_from_preceding_header(self) -> None:
        soup = BeautifulSoup(
            """
            <div class="match-day">Thursday - 2026-03-19</div>
            <div class="match-row">
              <a href="/matches/45678/parivision-vs-nip">
                11:00 bo3 PARIVISION Ninjas in Pyjamas
              </a>
            </div>
            """,
            "html.parser",
        )
        node = self.fetcher._match_listing_nodes(soup)[0]
        context = self.fetcher._listing_context_node(node)

        self.assertEqual(self.fetcher._listing_day(context), date(2026, 3, 19))

    def test_reads_listing_day_even_with_many_preceding_match_rows(self) -> None:
        filler = "".join(
            f"""
            <div class="match-row">
              <a href="/matches/{50000 + idx}/filler-{idx}">
                10:00 bo3 Team{idx} Team{idx + 1}
              </a>
            </div>
            """
            for idx in range(320)
        )
        html = f"""
        <div class="match-day">Tuesday - 2026-04-14</div>
        {filler}
        <div class="match-row">
          <a href="/matches/2393224/vitality-vs-g2">
            16:00 bo3 Vitality G2
          </a>
        </div>
        """
        soup = BeautifulSoup(html, "html.parser")
        nodes = self.fetcher._match_listing_nodes(soup)
        target = next(node for node in nodes if self.fetcher._match_id(node) == 2393224)
        context = self.fetcher._listing_context_node(target)

        self.assertEqual(self.fetcher._listing_day(context), date(2026, 4, 14))

    def test_parses_team_stats_from_summary_rows_without_table(self) -> None:
        html = """
        <div class="stats-section">
          <div>Teams</div>
          <div>Team Maps K-D Diff K/D Rating 1.0</div>
          <div class="stats-row">
            <span>Europe</span>
            <a href="/stats/teams/11283/falcons">Falcons</a>
            <span>675</span>
            <span>+5438</span>
            <span>1.02</span>
            <span>1.01</span>
          </div>
          <div class="stats-row">
            <span>Mongolia</span>
            <a href="/stats/teams/106/the-mongolz">The MongolZ</a>
            <span>930</span>
            <span>+1594</span>
            <span>1.02</span>
            <span>1.00</span>
          </div>
        </div>
        """
        rows = self.fetcher._parse_stats_table(html, "team")

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["id"], 11283)
        self.assertEqual(rows[0]["name"], "Falcons")
        self.assertEqual(rows[0]["maps_played"], 675)
        self.assertEqual(rows[0]["kd"], 1.02)
        self.assertEqual(rows[0]["rating"], 1.01)

    def test_parses_team_map_stats_from_summary_page_without_table(self) -> None:
        html = """
        <div>Map overview</div>
        <div>Dust2</div>
        <div>Wins / draws / losses</div>
        <div>12 / 0 / 7</div>
        <div>Win rate</div>
        <div>63.2%</div>
        <div>Total rounds</div>
        <div>432</div>
        <div>Round win-% after getting first kill</div>
        <div>74.5%</div>
        <div>Round win-% after receiving first death</div>
        <div>28.1%</div>
        <div>Pick %</div>
        <div>18.0%</div>
        <div>Ban %</div>
        <div>11.0%</div>
        <div>Nuke</div>
        <div>Wins / draws / losses</div>
        <div>8 / 0 / 2</div>
        <div>Win rate</div>
        <div>80.0%</div>
        <div>Total rounds</div>
        <div>205</div>
        """
        stats = self.fetcher._parse_map_stats_table(html)

        self.assertEqual(stats["dust2"]["wins"], 12)
        self.assertEqual(stats["dust2"]["total"], 19)
        self.assertEqual(stats["dust2"]["win_pct"], 0.632)
        self.assertEqual(stats["dust2"]["total_rounds"], 432)
        self.assertEqual(stats["dust2"]["pick_pct"], 0.18)
        self.assertEqual(stats["nuke"]["wins"], 8)
        self.assertEqual(stats["nuke"]["total"], 10)
        self.assertEqual(stats["nuke"]["win_pct"], 0.8)

    def test_parses_team_map_stats_from_table_wdl_column(self) -> None:
        html = """
        <table class="stats-table">
          <thead>
            <tr><th>Map</th><th>W / D / L</th><th>Win %</th></tr>
          </thead>
          <tbody>
            <tr><td>Dust2</td><td>12 / 0 / 7</td><td>63.2%</td></tr>
            <tr><td>Nuke</td><td>8 / 0 / 2</td><td>80.0%</td></tr>
          </tbody>
        </table>
        """
        stats = self.fetcher._parse_map_stats_table(html)

        self.assertEqual(stats["dust2"]["wins"], 12)
        self.assertEqual(stats["dust2"]["total"], 19)
        self.assertEqual(stats["dust2"]["win_pct"], 0.632)
        self.assertEqual(stats["nuke"]["wins"], 8)
        self.assertEqual(stats["nuke"]["total"], 10)
        self.assertEqual(stats["nuke"]["win_pct"], 0.8)

    def test_parses_player_stats_from_player_page_summary(self) -> None:
        html = """
        <div>1.14</div>
        <div>Rating 1.0</div>
        <div>0.66</div>
        <div>DPR</div>
        <div>71.7%</div>
        <div>KAST</div>
        <div>85.0</div>
        <div>ADR</div>
        <div>0.78</div>
        <div>KPR</div>
        <div>Opening success</div>
        <div>54.9%</div>
        <div>Win% after opening kill</div>
        <div>83.8%</div>
        <div>Statistics</div>
        <div>Total kills 44905</div>
        <div>Headshot %51.3%</div>
        <div>K/D Ratio 1.18</div>
        <div>Damage / Round 85.0</div>
        <div>Grenade dmg / Round 5.0</div>
        <div>Maps played 2237</div>
        <div>Kills / round 0.78</div>
        <div>Deaths / round 0.66</div>
        <div>Impact rating 1.30</div>
        <div>Featured ratings Rating 2.0</div>
        <div>1.18</div>
        <div>1on1 win percentage 62.5%</div>
        """
        stats = self.fetcher._parse_player_stats_page(html, 3741, "NiKo")

        self.assertEqual(stats["id"], 3741)
        self.assertEqual(stats["name"], "NiKo")
        self.assertEqual(stats["rating"], 1.14)
        self.assertEqual(stats["rating_2_0"], 1.18)
        self.assertEqual(stats["impact"], 1.30)
        self.assertEqual(stats["adr"], 85.0)
        self.assertEqual(stats["kpr"], 0.78)
        self.assertEqual(stats["dpr"], 0.66)
        self.assertEqual(stats["hs_pct"], 51.3)
        self.assertEqual(stats["opening_duel_win_pct"], 54.9)
        self.assertEqual(stats["opening_kill_win_pct"], 83.8)
        self.assertEqual(stats["utility_damage"], 5.0)
        self.assertEqual(stats["clutch_win_pct"], 62.5)

    def test_parses_live_style_rating_2_summary_from_player_page(self) -> None:
        html = """
        <div>1.04</div>
        <div>Rating 2.0</div>
        <div>0.68</div>
        <div>DPR</div>
        <div>68.3%</div>
        <div>KAST</div>
        <div>73.3</div>
        <div>ADR</div>
        <div>0.69</div>
        <div>KPR</div>
        <div>Statistics</div>
        <div>Total kills 586</div>
        <div>Headshot % 42.0%</div>
        <div>K/D Ratio 1.02</div>
        <div>Damage per round 73.3</div>
        <div>Maps played 54</div>
        <div>Kills per round 0.69</div>
        <div>Deaths per round 0.68</div>
        <div>Impact rating 1.00</div>
        """
        stats = self.fetcher._parse_player_stats_page(html, 20336, "arTisT")

        self.assertEqual(stats["id"], 20336)
        self.assertEqual(stats["name"], "arTisT")
        self.assertEqual(stats["rating"], 1.04)
        self.assertEqual(stats["rating_2_0"], 1.04)
        self.assertEqual(stats["adr"], 73.3)
        self.assertEqual(stats["kpr"], 0.69)
        self.assertEqual(stats["dpr"], 0.68)
        self.assertEqual(stats["impact"], 1.0)
        self.assertEqual(stats["hs_pct"], 42.0)

    def test_parses_profile_style_rating_3_summary_from_player_page(self) -> None:
        html = """
        <h2>arTisT statistics(Past 3 months • 46 maps)</h2>
        <div>Rating 3.0</div>
        <div>1.10</div>
        <div>Firepower</div>
        <div>76/100</div>
        <div>Opening</div>
        <div>58/100</div>
        <div>Clutching</div>
        <div>85/100</div>
        <div>Utility</div>
        <div>78/100</div>
        <a href="/stats/players/20336/artist">Complete statistics for arTisT</a>
        """
        stats = self.fetcher._parse_player_stats_page(html, 20336, "arTisT")

        self.assertEqual(stats["id"], 20336)
        self.assertEqual(stats["name"], "arTisT")
        self.assertEqual(stats["rating_3_0"], 1.10)
        self.assertEqual(stats["rating"], 1.10)
        self.assertEqual(stats["maps_played"], 46)

    def test_returns_empty_payload_for_zero_map_player_stats_page(self) -> None:
        html = """
        <div>Show player average</div>
        <div>Rating 1.0</div>
        <div>Rating 1.0</div>
        <div>0.00</div>
        <div>DPR</div>
        <div>0.00</div>
        <div>ADR</div>
        <div>-</div>
        <div>KPR</div>
        <div>0.00</div>
        <div>Statistics</div>
        <div>Total kills 0</div>
        <div>Headshot %0.0%</div>
        <div>K/D Ratio 0.00</div>
        <div>Maps played 0</div>
        <div>Kills / round 0.00</div>
        <div>Deaths / round 0.00</div>
        """
        stats = self.fetcher._parse_player_stats_page(html, 20336, "arTisT")

        self.assertEqual(stats["id"], 20336)
        self.assertEqual(stats["name"], "arTisT")
        self.assertEqual(stats["maps_played"], 0)
        self.assertEqual(stats["rating"], 0.0)
        self.assertEqual(stats["kpr"], 0.0)
        self.assertEqual(stats["dpr"], 0.0)
        self.assertEqual(stats["hs_pct"], 0.0)

    def test_derives_team_stats_from_player_stats(self) -> None:
        players = [
            {
                "stats_3m": {
                    "rating_2_0": 1.20,
                    "adr": 80.0,
                    "kpr": 0.80,
                    "dpr": 0.65,
                    "opening_duel_win_pct": 55.0,
                    "opening_kill_win_pct": 82.0,
                    "utility_damage": 4.0,
                }
            },
            {
                "stats_3m": {
                    "rating_2_0": 1.00,
                    "adr": 70.0,
                    "kpr": 0.70,
                    "dpr": 0.70,
                    "opening_duel_win_pct": 45.0,
                    "opening_kill_win_pct": 78.0,
                    "utility_damage": 6.0,
                }
            },
        ]
        stats = self.fetcher._derive_team_stats_from_players(players, "stats_3m")

        self.assertEqual(stats["rating_2_0"], 1.1)
        self.assertEqual(stats["adr"], 75.0)
        self.assertAlmostEqual(stats["k_d_ratio"], 1.1111, places=4)
        self.assertEqual(stats["opening_duel_win_pct"], 50.0)
        self.assertEqual(stats["opening_kill_win_pct"], 80.0)
        self.assertEqual(stats["utility_damage"], 5.0)

    def test_parses_match_page_lineups_and_maps_them_to_teams(self) -> None:
        soup = BeautifulSoup(
            """
            <div>Lineups</div>
            <a href="/team/11283/falcons">Falcons</a>
            <a href="/player/3741/niko">NiKo</a>
            <a href="/player/12018/teses">TeSeS</a>
            <a href="/player/19677/kyxsan">kyxsan</a>
            <a href="/player/19230/m0nesy">m0NESY</a>
            <a href="/player/24177/kyousuke">kyousuke</a>
            <a href="/team/6673/nrg">NRG</a>
            <a href="/player/7687/nitr0">nitr0</a>
            <a href="/player/13249/osee">oSee</a>
            <a href="/player/16717/br0">br0</a>
            <a href="/player/8711/sonic">Sonic</a>
            <a href="/player/13578/grim">Grim</a>
            <div>Top player in match</div>
            """,
            "html.parser",
        )

        lineups = self.fetcher._match_page_lineups(soup)
        by_team = self.fetcher._match_lineups_by_team(
            teams=[{"id": 11283, "name": "Falcons"}, {"id": 6673, "name": "NRG"}],
            lineups=lineups,
        )

        self.assertEqual(len(lineups), 2)
        self.assertEqual(len(by_team[11283]), 5)
        self.assertEqual(by_team[11283][0]["name"], "NiKo")
        self.assertEqual(by_team[6673][-1]["name"], "Grim")

    def test_team_lineup_selection_marks_standins_and_coach(self) -> None:
        entries, metadata = self.fetcher._team_lineup_selection(
            team_context={
                "players": {
                    "NiKo": 3741,
                    "TeSeS": 12018,
                    "kyxsan": 19677,
                    "m0NESY": 19230,
                    "kyousuke": 24177,
                },
                "coach": "zonic",
            },
            lineup_players=[
                {"id": 3741, "name": "NiKo"},
                {"id": 12018, "name": "TeSeS"},
                {"id": 19677, "name": "kyxsan"},
                {"id": 55555, "name": "s1mple"},
                {"id": 77777, "name": "zonic"},
            ],
            lineup_confirmed=True,
        )

        self.assertEqual(len(entries), 5)
        self.assertTrue(metadata["confirmed_lineup"])
        self.assertEqual(metadata["lineup_overlap_count"], 3)
        self.assertEqual(metadata["standin_count"], 2)
        self.assertEqual(metadata["coach_standin_count"], 1)
        self.assertEqual(metadata["standins"][0]["name"], "s1mple")
        self.assertTrue(
            any(player["is_coach_standin"] for player in metadata["lineup_players"])
        )

    def test_cloudflare_challenge_detected_even_when_large(self) -> None:
        html = (
            "<!DOCTYPE html><html><head><title>Just a moment...</title></head>"
            "<body><div>Cloudflare Ray ID</div>"
            + (" " * 31_000)
            + "</body></html>"
        )

        self.assertTrue(_is_cloudflare_block(html))

    def test_browser_proxy_options_parse_auth_url(self) -> None:
        proxy = _browser_proxy_options("http://user:p%40ss@example.test:1234")

        self.assertEqual(
            proxy,
            {
                "server": "http://example.test:1234",
                "username": "user",
                "password": "p@ss",
            },
        )

    def test_parse_csapi_match_result(self) -> None:
        result = self.fetcher._parse_csapi_match_result(
            {
                "id": 2394164,
                "team1": {"name": "Liquid", "score": 2},
                "team2": {"name": "M80", "score": 1},
                "event": "IEM Atlanta 2026",
                "date": "2026-05-13",
            }
        )

        self.assertEqual(
            result,
            {
                "match_id": 2394164,
                "team1": "Liquid",
                "team2": "M80",
                "score1": 2,
                "score2": 1,
                "event_name": "IEM Atlanta 2026",
                "date": "2026-05-13",
                "source": "csapi",
            },
        )


if __name__ == "__main__":
    unittest.main()
