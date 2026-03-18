"""
Quick scraper smoke test.
Run: python test_scraper.py
"""

import asyncio

from data_fetcher import HLTVDataFetcher, get_match_detail, get_upcoming_matches


def _show_match(label: str, match: dict) -> None:
    print(f"\n      {label}")
    print(f"      Match      : {match.get('team1', '?')} vs {match.get('team2', '?')}")
    print(f"      Event      : {match.get('event_name', '?')}")
    print(f"      Star rating: {match.get('star_rating', '?')}")
    print(f"      Best of    : {match.get('best_of', '?')}")
    print(f"      Match ID   : {match.get('match_id', '?')}")
    print(f"      Team 1 ID  : {match.get('team1_id', '?')}")
    print(f"      Team 2 ID  : {match.get('team2_id', '?')}")


async def main() -> None:
    print("=" * 60)
    print("CS2 Scraper Smoke Test")
    print("=" * 60)

    print("\n[1/4] Loading https://www.hltv.org/matches ...")
    fetcher = HLTVDataFetcher()
    try:
        html = await fetcher._fetch_text("https://www.hltv.org/matches")
        blocked = "just a moment" in html.lower() or len(html) < 20_000
        print(f"      Page size : {len(html):,} bytes")
        print(f"      CF blocked: {blocked}")
        if blocked:
            print("\n  x  Cloudflare is blocking requests.")
            print(
                "     Try restarting - Camoufox picks a fresh fingerprint each launch."
            )
            return
        print("      OK  Page loaded")
    except Exception as exc:
        print(f"  x  Failed to load page: {exc}")
        return
    finally:
        await fetcher.aclose()

    print("\n[2/4] Fetching matches (7 days, min star rating = 1) ...")
    try:
        matches = await get_upcoming_matches(days=7, min_star_rating=1, use_cache=False)
        print(f"      Found {len(matches)} match(es)")
        if not matches:
            print("\n  x  No matches found. HLTV page may have changed structure.")
            return
        print("      OK  Matches found")
    except Exception as exc:
        print(f"  x  Match fetch failed: {exc}")
        return

    print("\n[3/4] Enriching first discovered match ...")
    listing_match = matches[0]
    try:
        enriched_match = await get_match_detail(
            match_id=int(listing_match["match_id"]),
            candidate=listing_match,
            use_cache=False,
        )
        print("      OK  Match detail fetched")
    except Exception as exc:
        print(f"  x  Match detail fetch failed: {exc}")
        return

    print("\n[4/4] First match details:")
    _show_match("Listing page snapshot:", listing_match)
    _show_match("Enriched match detail:", enriched_match)

    print("\n" + "=" * 60)
    print(f"OK  Scraper working - {len(matches)} match(es) available")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
