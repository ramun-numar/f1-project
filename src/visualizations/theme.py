import base64
from functools import lru_cache
from pathlib import Path


# shared team colors by season for the dashboard charts
TEAM_COLORS = {
    2020: {
        "alfa-romeo": "#9B0000",
        "alphatauri": "#FFFFFF",
        "ferrari": "#DC0000",
        "haas": "#787878",
        "mclaren": "#FF8700",
        "mercedes": "#00D2BE",
        "racing-point": "#F596C8",
        "red-bull": "#1E41FF",
        "renault": "#FFF500",
        "williams": "#0082FA"
    },
    2021: {
        "alfa-romeo": "#900000",
        "alphatauri": "#2B4562",
        "alpine": "#0090FF",
        "aston-martin": "#006F62",
        "ferrari": "#DC0004",
        "haas": "#FFFFFF",
        "mclaren": "#FF9800",
        "mercedes": "#00D2BE",
        "red-bull": "#0600EF",
        "williams": "#005AFF"
    },
    2022: {
        "alfa-romeo": "#B12039",
        "alphatauri": "#4E7C9B",
        "alpine": "#2293D1",
        "aston-martin": "#2D826D",
        "ferrari": "#ED1C24",
        "haas": "#B6BABD",
        "mclaren": "#F58020",
        "mercedes": "#6CD3BF",
        "red-bull": "#1E5BC6",
        "williams": "#37BEDD"
    },
    2023: {
        "alfa-romeo": "#C92D4B",
        "alphatauri": "#5E8FAA",
        "alpine": "#2293D1",
        "aston-martin": "#358C75",
        "ferrari": "#F91536",
        "haas": "#B6BABD",
        "mclaren": "#F58020",
        "mercedes": "#6CD3BF",
        "red-bull": "#3671C6",
        "williams": "#37BEDD"
    },
    2024: {
        "alpine": "#0093CC",
        "aston-martin": "#229971",
        "ferrari": "#E8002D",
        "haas": "#B6BABD",
        "kick-sauber": "#52E252",
        "mclaren": "#FF8000",
        "mercedes": "#27F4D2",
        "rb": "#6692FF",
        "red-bull": "#3671C6",
        "williams": "#64C4FF"
    },
    2025: {
        "alpine": "#0093CC",
        "aston-martin": "#229971",
        "ferrari": "#E80020",
        "haas": "#B6BABD",
        "kick-sauber": "#52E252",
        "mclaren": "#FF8000",
        "mercedes": "#27F4D2",
        "racing-bulls": "#6692FF",
        "red-bull": "#3671C6",
        "williams": "#64C4FF"
    },
    2026: {
        "alpine": "#0093CC",
        "aston-martin": "#229971",
        "audi": "#FF2D00",
        "cadillac": "#444444",
        "ferrari": "#E80020",
        "haas": "#B6BABD",
        "mclaren": "#FF8000",
        "mercedes": "#27F4D2",
        "racing-bulls": "#6692FF",
        "red-bull": "#3671C6",
        "williams": "#64C4FF"
    }
}


@lru_cache(maxsize=256)
def team_logo(constructor_id, season):
    # keep the logo tied to the constructor and season shown on the page
    folder = (
        Path(__file__).resolve().parents[2]
        / "assets" / "team_logos" / str(int(season))
    )

    for extension, mime in [("svg", "image/svg+xml"), ("png", "image/png")]:
        path = folder / f"{constructor_id}.{extension}"

        if path.is_file():
            content = path.read_bytes()

            # make dark logos readable on the dark table background
            color = {
                "mercedes": "#FFFFFF",
                "cadillac": "#FFFFFF",
                "audi": "#FF2D00",
                "aston-martin": TEAM_COLORS.get(int(season), {}).get(
                    "aston-martin", "#229971"
                ),
            }.get(constructor_id)

            if extension == "svg" and color:
                svg = content.decode("utf-8")

                for dark in ["black", "#1D1D1B", "#000000", "#000"]:
                    svg = svg.replace(f'fill="{dark}"', f'fill="{color}"')

                content = svg.encode("utf-8")

            encoded = base64.b64encode(content).decode("ascii")
            image = f"data:{mime};base64,{encoded}"

            # let the table background show through
            badge = (
                '<svg xmlns="http://www.w3.org/2000/svg" width="44" height="30" '
                'viewBox="0 0 44 30">'
                f'<image href="{image}" x="3" y="3" width="38" height="24" '
                'preserveAspectRatio="xMidYMid meet"/></svg>'
            )

            return "data:image/svg+xml;base64," + base64.b64encode(
                badge.encode("utf-8")
            ).decode("ascii")

    return None