import json
import math
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st


def _name_key(value):
    # match names independently of accents and punctuation
    text = unicodedata.normalize("NFKD", str(value)).casefold()
    return "".join(character for character in text if character.isalnum())


def _market_prices(event):
    rows = []
    for market in event["markets"]:
        labels = json.loads(market["outcomes"])
        prices = json.loads(market["outcomePrices"])
        price = float(prices[labels.index("Yes")])
        if not math.isfinite(price) or not 0 <= price <= 1:
            raise ValueError("Invalid market price")
        rows.append((market["groupItemTitle"], price))

    # normalize over the entire market before selecting the displayed drivers
    total = sum(price for _, price in rows)
    if total <= 0:
        raise ValueError("Market prices are unavailable")
    return {_name_key(name): price / total * 100 for name, price in rows}


@st.cache_data(ttl=900, show_spinner=False)
def _load_market(season):
    slug = f"{season}-f1-drivers-champion"
    request = Request(
        f"https://gamma-api.polymarket.com/events/slug/{slug}",
        headers={"User-Agent": "F1 championship dashboard"},
    )
    with urlopen(request, timeout=10) as response:
        event = json.load(response)
    fetched_at = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    return event, fetched_at


def render_market_comparison(timeline, season, selected_round):
    with st.container(border=True):
        st.subheader("Our Model vs Market")
        source_url = f"https://polymarket.com/event/{season}-f1-drivers-champion"

        try:
            event, fetched_at = _load_market(int(season))
            if event.get("closed"):
                st.info("The championship market has closed; live title odds are no longer available.")
                st.markdown(f"[View the market on Polymarket]({source_url})")
                return
            prices = _market_prices(event)
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            st.info("Market odds are currently unavailable.")
            return

        latest = timeline.loc[timeline["round"].eq(selected_round)].copy()
        latest["Our model (%)"] = latest["title_probability_pct"]
        latest["Market (%)"] = latest["driverId"].map(
            lambda driver_id: prices.get(_name_key(driver_id))
        )
        latest["Difference (pp)"] = latest["Our model (%)"] - latest["Market (%)"]

        # include the leading contenders from either source
        latest["priority"] = latest[["Our model (%)", "Market (%)"]].max(axis=1)
        comparison = latest.sort_values("priority", ascending=False).head(5)
        comparison = comparison.rename(columns={"name": "Driver"})
        st.dataframe(
            comparison[["Driver", "Our model (%)", "Market (%)", "Difference (pp)"]],
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.1f")
                for column in ["Our model (%)", "Market (%)", "Difference (pp)"]
            },
        )
        st.caption(
            f"Model: after round {selected_round}. "
            f"Market: fetched {fetched_at}, cached for 15 minutes. "
            "The two sources may include different information. "
            "Market prices are normalized across all listed outcomes; "
            "missing quotes remain blank. Positive differences favour our model."
        )
        st.markdown(f"Source: [Polymarket]({source_url})")


# historical markets use different event names across seasons
HISTORICAL_MARKETS = {
    2024: "f1-2024-season-winner",
    2025: "f1-drivers-champion",
    2026: "2026-f1-drivers-champion",
}


def _read_json(url):
    request = Request(url, headers={"User-Agent": "F1 championship dashboard"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def _historical_price(market, start, cutoff):
    labels = json.loads(market["outcomes"])
    yes_index = labels.index("Yes")

    # a settled outcome was already known if its resolution preceded the snapshot
    closed_at = pd.to_datetime(market.get("closedTime"), utc=True, errors="coerce")
    if market.get("umaResolutionStatus") == "resolved" and pd.notna(closed_at):
        if int(closed_at.timestamp()) <= cutoff:
            price = float(json.loads(market["outcomePrices"])[yes_index])
            if price in (0.0, 1.0):
                return price

    token_ids = json.loads(market["clobTokenIds"])
    query = urlencode({
        "market": token_ids[yes_index],
        "startTs": start,
        "endTs": cutoff,
        "fidelity": 60,
    })
    history = _read_json(f"https://clob.polymarket.com/prices-history?{query}")["history"]

    # only use quotes after this race and at or before the selected snapshot
    available = [point for point in history if start <= int(point["t"]) <= cutoff]
    if not available:
        raise ValueError("No historical quote available")
    price = float(max(available, key=lambda point: int(point["t"]))["p"])
    if not math.isfinite(price) or not 0 <= price <= 1:
        raise ValueError("Invalid historical quote")
    return price


@st.cache_data(ttl=3600, show_spinner=False)
def _load_historical_market(season, start, cutoff):
    slug = HISTORICAL_MARKETS[season]
    event = _read_json(f"https://gamma-api.polymarket.com/events/slug/{slug}")
    markets = event["markets"]

    # exclude unused placeholders from augmented championship markets
    if event.get("negRiskAugmented"):
        markets = [
            market for market in markets
            if not market.get("negRiskOther")
            and not market["groupItemTitle"].startswith("Driver ")
        ]
    if not markets:
        raise ValueError("No market outcomes available")

    # fetch the independent driver histories together to keep loading time short
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(
            lambda market: _historical_price(market, start, cutoff), markets
        ))

    total = sum(values)
    if total <= 0:
        raise ValueError("Historical prices are unavailable")
    return {
        _name_key(market["groupItemTitle"]): value / total * 100
        for market, value in zip(markets, values)
    }


def render_archive_market_comparison(tables, race):
    from data import dashboard_data as dd

    with st.container(border=True):
        st.subheader("Our Model vs Market")
        season, rnd = race["year"], race["round"]
        if season not in HISTORICAL_MARKETS:
            st.info("No historical market source is configured for this season.")
            return

        timeline = pd.DataFrame(dd.championship_timeline(tables, season))
        if timeline.empty or not timeline["round"].eq(rnd).any():
            st.info("No championship forecast saved for this round yet.")
            return

        # use a consistent post-race snapshot rather than today's market prices
        start = pd.Timestamp(race["start"])
        if pd.isna(start):
            st.info("The race time is unavailable for this historical comparison.")
            return
        cutoff = start.normalize() + pd.Timedelta(days=1, hours=8)
        if cutoff > pd.Timestamp.now(tz="UTC"):
            st.info("The post-race market snapshot is not available yet.")
            return

        winner = tables["results"].loc[
            tables["results"]["raceId"].eq(race["id"])
            & tables["results"]["positionNumber"].eq(1), "timeMillis"
        ].dropna()
        duration = (
            pd.Timedelta(milliseconds=float(winner.iloc[0]))
            if not winner.empty else pd.Timedelta(hours=4)
        )
        finish = start + duration

        try:
            with st.spinner("Loading historical market odds…"):
                prices = _load_historical_market(
                    int(season), int(finish.timestamp()), int(cutoff.timestamp())
                )
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            st.info("Complete historical market odds are unavailable for this round.")
            return

        # handle the alternative names used by the historical markets
        aliases = {"kimi-antonelli": "Andrea Kimi Antonelli", "carlos-sainz-jr": "Carlos Sainz"}

        def driver_price(driver_id):
            key = _name_key(driver_id)
            return prices.get(key, prices.get(_name_key(aliases.get(driver_id, ""))))

        latest = timeline.loc[timeline["round"].eq(rnd)].copy()
        latest["Our model (%)"] = latest["title_probability_pct"]
        latest["Market (%)"] = latest["driverId"].map(driver_price)
        latest["Difference (pp)"] = latest["Our model (%)"] - latest["Market (%)"]
        latest["priority"] = latest[["Our model (%)", "Market (%)"]].max(axis=1)
        comparison = latest.sort_values("priority", ascending=False).head(5)
        comparison = comparison.rename(columns={"name": "Driver"})
        st.dataframe(
            comparison[["Driver", "Our model (%)", "Market (%)", "Difference (pp)"]],
            hide_index=True,
            width="stretch",
            column_config={
                column: st.column_config.NumberColumn(format="%.1f")
                for column in ["Our model (%)", "Market (%)", "Difference (pp)"]
            },
        )
        st.caption(
            f"Model: after round {rnd}. Market snapshot: {cutoff:%d %b %Y, %H:%M UTC}. "
            "Uses the latest available quote after the race and before this snapshot, "
            "plus outcomes already resolved at that time. "
            "Market prices are normalized across all listed outcomes. "
            "Unlisted drivers remain blank and may be included in the market's Other outcome. "
            "Positive differences favour our model."
        )
        st.markdown(f"Source: [Polymarket](https://polymarket.com/event/{HISTORICAL_MARKETS[season]})")
