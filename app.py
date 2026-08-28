"""
⚽ La Liga + Champions League Bet Builder
A Streamlit web app for ML-powered football betting predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================
API_KEY = "efe616f90cee646048cc4a9fbc08f7ba"
ODDS_API_BASE = "https://api.the-odds-api.com/v4/sports"
SPORTS = ["soccer_spain_la_liga", "soccer_uefa_champs_league"]
REGIONS = "uk,eu"
MARKETS = "h2h"
ODDS_FORMAT = "decimal"

BOOKMAKER_PRIORITY = [
    "bet365", "williamhill", "paddypower", 
    "unibet_eu", "betway", "sport888"
]

# Team name mapping: football-data.co.uk → The Odds API
TEAM_NAME_MAP = {
    "Real Madrid": "Real Madrid",
    "Barcelona": "FC Barcelona",
    "Ath Madrid": "Atletico Madrid",
    "Ath Bilbao": "Athletic Bilbao",
    "Betis": "Real Betis",
    "Sociedad": "Real Sociedad",
    "Espanol": "Espanyol",
    "Sp Gijon": "Sporting Gijon",
    "La Coruna": "Deportivo La Coruna",
    "Celta": "Celta Vigo",
    "Eibar": "SD Eibar",
    "Leganes": "CD Leganes",
    "Alaves": "Deportivo Alaves",
    "Vallecano": "Rayo Vallecano",
    "Malaga": "Malaga CF",
    "Las Palmas": "UD Las Palmas",
    "Girona": "Girona FC",
    "Huesca": "SD Huesca",
    "Valladolid": "Real Valladolid",
    "Mallorca": "RCD Mallorca",
    "Cadiz": "Cadiz CF",
    "Elche": "Elche CF",
    "Granada": "Granada CF",
    "Almeria": "UD Almeria",
    "Getafe": "Getafe CF",
    "Osasuna": "CA Osasuna",
    "Sevilla": "Sevilla FC",
    "Valencia": "Valencia CF",
    "Villarreal": "Villarreal CF",
    "Levante": "Levante UD",
}

# Reverse mapping for odds → historical data lookup
REVERSE_TEAM_MAP = {v: k for k, v in TEAM_NAME_MAP.items()}

# ============================================================
# PAGE CONFIG & CUSTOM CSS
# ============================================================
st.set_page_config(
    page_title="⚽ La Liga Bet Builder",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Dark theme enhancements */
    .stApp {
        background-color: #0e1117;
    }
    
    /* Match cards */
    .match-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #2d3548 100%);
        border: 1px solid #3d4f6f;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .match-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(59, 130, 246, 0.3);
    }
    
    /* Real Madrid highlight */
    .match-card-gold {
        background: linear-gradient(135deg, #1a1a0e 0%, #3d3520 100%);
        border: 2px solid #ffd700;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        box-shadow: 0 2px 12px rgba(255, 215, 0, 0.2);
    }
    
    /* Market cards */
    .market-card {
        background: #1e2433;
        border: 1px solid #3d4f6f;
        border-radius: 10px;
        padding: 14px;
        margin: 6px 0;
    }
    
    /* Confidence badges */
    .badge-high {
        background: #065f46;
        color: #34d399;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-medium {
        background: #78350f;
        color: #fbbf24;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-low {
        background: #7f1d1d;
        color: #f87171;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    
    /* Combo section */
    .combo-safe {
        background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
        border: 1px solid #34d399;
        border-radius: 12px;
        padding: 16px;
        margin: 10px 0;
    }
    .combo-risk {
        background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
        border: 1px solid #f87171;
        border-radius: 12px;
        padding: 16px;
        margin: 10px 0;
    }
    
    /* Mobile responsive */
    @media (max-width: 768px) {
        .stColumns > div {
            min-width: 100% !important;
        }
    }
    
    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }
    
    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING & MODEL TRAINING
# ============================================================

@st.cache_data(ttl=3600, show_spinner="📥 Downloading 10 years of La Liga data...")
def load_historical_data():
    """Download 10 seasons of La Liga data from football-data.co.uk"""
    seasons = [
        "1516", "1617", "1718", "1819", "1920",
        "2021", "2122", "2223", "2324", "2425"
    ]
    base_url = "https://www.football-data.co.uk/mmz4281/{season}/SP1.csv"
    
    all_data = []
    loaded_seasons = []
    
    for season in seasons:
        url = base_url.format(season=season)
        try:
            df = pd.read_csv(url, on_bad_lines='skip', encoding='latin-1')
            if len(df) > 0:
                df['Season'] = season
                all_data.append(df)
                loaded_seasons.append(season)
        except Exception:
            continue
    
    if not all_data:
        return pd.DataFrame(), []
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Standardize column names
    col_map = {
        'HomeTeam': 'HomeTeam', 'AwayTeam': 'AwayTeam',
        'FTHG': 'FTHG', 'FTAG': 'FTAG', 'FTR': 'FTR',
        'HS': 'HS', 'AS': 'AS', 'HST': 'HST', 'AST': 'AST',
        'HC': 'HC', 'AC': 'AC', 'HF': 'HF', 'AF': 'AF',
        'HY': 'HY', 'AY': 'AY', 'HR': 'HR', 'AR': 'AR',
    }
    
    for col in col_map.values():
        if col not in combined.columns:
            combined[col] = 0
    
    # Fill NaN with 0
    combined = combined.fillna(0)
    
    return combined, loaded_seasons


def engineer_features(df):
    """Create ML features from historical match data"""
    features = []
    targets = []
    
    teams = df['HomeTeam'].unique().tolist()
    
    for idx in range(len(df)):
        row = df.iloc[idx]
        home = row['HomeTeam']
        away = row['AwayTeam']
        
        # Get historical matches before this game
        prev = df.iloc[:idx]
        
        # Home team stats (last 10 home matches)
        home_matches = prev[prev['HomeTeam'] == home].tail(10)
        away_matches = prev[prev['AwayTeam'] == away].tail(10)
        
        if len(home_matches) < 3 or len(away_matches) < 3:
            continue
        
        # Home team features
        home_goals_scored = home_matches['FTHG'].mean() if len(home_matches) > 0 else 0
        home_goals_conceded = home_matches['FTAG'].mean() if len(home_matches) > 0 else 0
        home_win_rate = (home_matches['FTR'] == 'H').mean() if len(home_matches) > 0 else 0
        home_shots = home_matches['HS'].mean() if len(home_matches) > 0 else 0
        home_sot = home_matches['HST'].mean() if len(home_matches) > 0 else 0
        home_corners = home_matches['HC'].mean() if len(home_matches) > 0 else 0
        
        # Away team features
        away_goals_scored = away_matches['FTAG'].mean() if len(away_matches) > 0 else 0
        away_goals_conceded = away_matches['FTHG'].mean() if len(away_matches) > 0 else 0
        away_win_rate = (away_matches['FTR'] == 'A').mean() if len(away_matches) > 0 else 0
        away_shots = away_matches['AS'].mean() if len(away_matches) > 0 else 0
        away_sot = away_matches['AST'].mean() if len(away_matches) > 0 else 0
        away_corners = away_matches['AC'].mean() if len(away_matches) > 0 else 0
        
        # Cards
        home_cards = (home_matches['HY'].mean() + home_matches['HR'].mean() * 2) if len(home_matches) > 0 else 0
        away_cards = (away_matches['AY'].mean() + away_matches['AR'].mean() * 2) if len(away_matches) > 0 else 0
        
        feature_row = [
            home_goals_scored, home_goals_conceded, home_win_rate,
            home_shots, home_sot, home_corners, home_cards,
            away_goals_scored, away_goals_conceded, away_win_rate,
            away_shots, away_sot, away_corners, away_cards,
            home_goals_scored - away_goals_conceded,  # attack vs defense
            away_goals_scored - home_goals_conceded,
        ]
        
        features.append(feature_row)
        
        # Target: 0=Home, 1=Draw, 2=Away
        result_map = {'H': 0, 'D': 1, 'A': 2}
        targets.append(result_map.get(row['FTR'], 0))
    
    feature_names = [
        'home_goals_scored', 'home_goals_conceded', 'home_win_rate',
        'home_shots', 'home_sot', 'home_corners', 'home_cards',
        'away_goals_scored', 'away_goals_conceded', 'away_win_rate',
        'away_shots', 'away_sot', 'away_corners', 'away_cards',
        'home_attack_vs_away_def', 'away_attack_vs_home_def',
    ]
    
    return np.array(features), np.array(targets), feature_names


@st.cache_resource(show_spinner="🧠 Training ML models...")
def train_models(_df):
    """Train Random Forest + Gradient Boosting ensemble"""
    X, y, feature_names = engineer_features(_df)
    
    if len(X) == 0:
        return None, None, None, 0, 0, 0, []
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    
    # Gradient Boosting
    gb = GradientBoostingClassifier(n_estimators=150, random_state=42, max_depth=5)
    gb.fit(X_train, y_train)
    gb_acc = accuracy_score(y_test, gb.predict(X_test))
    
    return rf, gb, feature_names, rf_acc, gb_acc, len(X), feature_names


# ============================================================
# ODDS FETCHING
# ============================================================

def fetch_odds():
    """Fetch live odds from The Odds API v4"""
    all_matches = []
    
    for sport in SPORTS:
        url = f"{ODDS_API_BASE}/{sport}/odds"
        params = {
            "apiKey": API_KEY,
            "regions": REGIONS,
            "markets": MARKETS,
            "oddsFormat": ODDS_FORMAT,
        }
        
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                for match in data:
                    match['competition'] = 'Champions League' if 'champs' in sport else 'La Liga'
                all_matches.extend(data)
        except Exception:
            continue
    
    return all_matches


def get_best_bookmaker_odds(match):
    """Get odds from preferred bookmaker"""
    bookmakers = match.get('bookmakers', [])
    
    if not bookmakers:
        return None, None
    
    # Try priority order
    for bm_name in BOOKMAKER_PRIORITY:
        for bm in bookmakers:
            if bm['key'] == bm_name:
                markets = bm.get('markets', [])
                for market in markets:
                    if market['key'] == 'h2h':
                        outcomes = market['outcomes']
                        return outcomes, bm['title']
    
    # Fallback to first available
    bm = bookmakers[0]
    markets = bm.get('markets', [])
    for market in markets:
        if market['key'] == 'h2h':
            return market['outcomes'], bm['title']
    
    return None, None


# ============================================================
# STATISTICS CALCULATIONS
# ============================================================

def get_team_stats(df, team_name):
    """Get comprehensive stats for a team from historical data"""
    # Try direct name and mapped name
    lookup_names = [team_name]
    if team_name in REVERSE_TEAM_MAP:
        lookup_names.append(REVERSE_TEAM_MAP[team_name])
    if team_name in TEAM_NAME_MAP:
        lookup_names.append(TEAM_NAME_MAP[team_name])
    
    home_matches = pd.DataFrame()
    away_matches = pd.DataFrame()
    
    for name in lookup_names:
        hm = df[df['HomeTeam'] == name]
        am = df[df['AwayTeam'] == name]
        if len(hm) > 0:
            home_matches = hm
        if len(am) > 0:
            away_matches = am
    
    # Last 10 each
    home_last10 = home_matches.tail(10)
    away_last10 = away_matches.tail(10)
    
    # Last 6 all matches combined (form)
    all_matches = pd.concat([
        home_matches.assign(is_home=True),
        away_matches.assign(is_home=False)
    ])
    if 'Date' in all_matches.columns:
        try:
            all_matches['Date'] = pd.to_datetime(all_matches['Date'], dayfirst=True, errors='coerce')
            all_matches = all_matches.sort_values('Date')
        except Exception:
            pass
    last6 = all_matches.tail(6)
    
    # Form (W/D/L)
    form = []
    for _, m in last6.iterrows():
        if m.get('is_home', True):
            if m.get('FTR') == 'H':
                form.append('W')
            elif m.get('FTR') == 'D':
                form.append('D')
            else:
                form.append('L')
        else:
            if m.get('FTR') == 'A':
                form.append('W')
            elif m.get('FTR') == 'D':
                form.append('D')
            else:
                form.append('L')
    
    # Stats
    stats = {
        'form': form if form else ['?'] * 6,
        'home_win_rate': (home_last10['FTR'] == 'H').mean() if len(home_last10) > 0 else 0.33,
        'away_win_rate': (away_last10['FTR'] == 'A').mean() if len(away_last10) > 0 else 0.25,
        'avg_goals_scored_home': home_last10['FTHG'].mean() if len(home_last10) > 0 else 1.3,
        'avg_goals_conceded_home': home_last10['FTAG'].mean() if len(home_last10) > 0 else 1.0,
        'avg_goals_scored_away': away_last10['FTAG'].mean() if len(away_last10) > 0 else 1.0,
        'avg_goals_conceded_away': away_last10['FTHG'].mean() if len(away_last10) > 0 else 1.3,
        'avg_corners_home': home_last10['HC'].mean() if len(home_last10) > 0 else 5.0,
        'avg_corners_away': away_last10['AC'].mean() if len(away_last10) > 0 else 4.0,
        'avg_cards_home': (home_last10['HY'].mean() + home_last10['HR'].mean()) if len(home_last10) > 0 else 2.0,
        'avg_cards_away': (away_last10['AY'].mean() + away_last10['AR'].mean()) if len(away_last10) > 0 else 2.0,
        'avg_sot_home': home_last10['HST'].mean() if len(home_last10) > 0 else 4.0,
        'avg_sot_away': away_last10['AST'].mean() if len(away_last10) > 0 else 3.0,
        'home_matches': len(home_last10),
        'away_matches': len(away_last10),
    }
    
    # Over 2.5 goals rate
    if len(home_last10) > 0:
        home_o25 = ((home_last10['FTHG'] + home_last10['FTAG']) > 2.5).mean()
    else:
        home_o25 = 0.5
    if len(away_last10) > 0:
        away_o25 = ((away_last10['FTHG'] + away_last10['FTAG']) > 2.5).mean()
    else:
        away_o25 = 0.5
    stats['over_25_rate'] = (home_o25 + away_o25) / 2
    
    # BTTS rate
    if len(home_last10) > 0:
        home_btts = ((home_last10['FTHG'] > 0) & (home_last10['FTAG'] > 0)).mean()
    else:
        home_btts = 0.5
    if len(away_last10) > 0:
        away_btts = ((away_last10['FTHG'] > 0) & (away_last10['FTAG'] > 0)).mean()
    else:
        away_btts = 0.5
    stats['btts_rate'] = (home_btts + away_btts) / 2
    
    return stats


def calculate_match_predictions(df, rf_model, gb_model, home_team, away_team):
    """Calculate all prediction markets for a match"""
    home_stats = get_team_stats(df, home_team)
    away_stats = get_team_stats(df, away_team)
    
    # Build feature vector
    features = np.array([[
        home_stats['avg_goals_scored_home'],
        home_stats['avg_goals_conceded_home'],
        home_stats['home_win_rate'],
        home_stats.get('avg_sot_home', 4.0) * 2,  # shots approximation
        home_stats.get('avg_sot_home', 4.0),
        home_stats['avg_corners_home'],
        home_stats['avg_cards_home'],
        away_stats['avg_goals_scored_away'],
        away_stats['avg_goals_conceded_away'],
        away_stats['away_win_rate'],
        away_stats.get('avg_sot_away', 3.0) * 2,
        away_stats.get('avg_sot_away', 3.0),
        away_stats['avg_corners_away'],
        away_stats['avg_cards_away'],
        home_stats['avg_goals_scored_home'] - away_stats['avg_goals_conceded_away'],
        away_stats['avg_goals_scored_away'] - home_stats['avg_goals_conceded_home'],
    ]]).astype(float)
    
    # Fill any NaN
    features = np.nan_to_num(features, nan=0.0)
    
    # ML predictions (ensemble)
    if rf_model is not None and gb_model is not None:
        rf_proba = rf_model.predict_proba(features)[0]
        gb_proba = gb_model.predict_proba(features)[0]
        # Ensemble average
        match_proba = (rf_proba * 0.5 + gb_proba * 0.5)
    else:
        match_proba = np.array([0.4, 0.3, 0.3])
    
    # Over 2.5 goals
    over_25_prob = (home_stats['over_25_rate'] + away_stats['over_25_rate']) / 2
    # Adjust with goal expectation
    expected_goals = home_stats['avg_goals_scored_home'] + away_stats['avg_goals_scored_away']
    if expected_goals > 2.8:
        over_25_prob = min(0.85, over_25_prob + 0.1)
    elif expected_goals < 2.0:
        over_25_prob = max(0.25, over_25_prob - 0.1)
    
    # BTTS
    btts_prob = (home_stats['btts_rate'] + away_stats['btts_rate']) / 2
    if home_stats['avg_goals_scored_home'] > 1.5 and away_stats['avg_goals_scored_away'] > 1.0:
        btts_prob = min(0.85, btts_prob + 0.05)
    
    # Over 9.5 corners
    expected_corners = home_stats['avg_corners_home'] + away_stats['avg_corners_away']
    over_corners_prob = min(0.85, max(0.25, 0.5 + (expected_corners - 9.5) * 0.1))
    
    # Over 3.5 cards
    expected_cards = home_stats['avg_cards_home'] + away_stats['avg_cards_away']
    over_cards_prob = min(0.85, max(0.25, 0.5 + (expected_cards - 3.5) * 0.12))
    
    # Over 4.5 SOT
    expected_sot = home_stats['avg_sot_home'] + away_stats['avg_sot_away']
    over_sot_prob = min(0.85, max(0.25, 0.5 + (expected_sot - 4.5) * 0.08))
    
    predictions = {
        'match_result': {
            'home': float(match_proba[0]),
            'draw': float(match_proba[1]),
            'away': float(match_proba[2]),
        },
        'over_25': float(over_25_prob),
        'btts': float(btts_prob),
        'over_corners': float(over_corners_prob),
        'over_cards': float(over_cards_prob),
        'over_sot': float(over_sot_prob),
        'home_stats': home_stats,
        'away_stats': away_stats,
        'expected_goals': expected_goals,
        'expected_corners': expected_corners,
        'expected_cards': expected_cards,
        'expected_sot': expected_sot,
    }
    
    return predictions


def get_confidence(prob):
    """Return confidence level"""
    if prob > 0.65:
        return "HIGH", "🟢"
    elif prob > 0.55:
        return "MEDIUM", "🟡"
    else:
        return "LOW", "🔴"


def get_head_to_head(df, team1, team2):
    """Get head-to-head record between two teams"""
    # Try all name variants
    names1 = [team1]
    names2 = [team2]
    if team1 in REVERSE_TEAM_MAP:
        names1.append(REVERSE_TEAM_MAP[team1])
    if team2 in REVERSE_TEAM_MAP:
        names2.append(REVERSE_TEAM_MAP[team2])
    if team1 in TEAM_NAME_MAP:
        names1.append(TEAM_NAME_MAP[team1])
    if team2 in TEAM_NAME_MAP:
        names2.append(TEAM_NAME_MAP[team2])
    
    h2h = pd.DataFrame()
    for n1 in names1:
        for n2 in names2:
            matches = df[
                ((df['HomeTeam'] == n1) & (df['AwayTeam'] == n2)) |
                ((df['HomeTeam'] == n2) & (df['AwayTeam'] == n1))
            ]
            if len(matches) > len(h2h):
                h2h = matches
    
    last6 = h2h.tail(6)
    
    if len(last6) == 0:
        return {'team1_wins': 0, 'draws': 0, 'team2_wins': 0, 'matches': 0}
    
    team1_wins = 0
    team2_wins = 0
    draws = 0
    
    for _, m in last6.iterrows():
        if m['FTR'] == 'D':
            draws += 1
        elif m['FTR'] == 'H':
            # Check who was home
            if m['HomeTeam'] in names1:
                team1_wins += 1
            else:
                team2_wins += 1
        else:  # Away win
            if m['AwayTeam'] in names1:
                team1_wins += 1
            else:
                team2_wins += 1
    
    return {
        'team1_wins': team1_wins,
        'draws': draws,
        'team2_wins': team2_wins,
        'matches': len(last6)
    }


# ============================================================
# UI COMPONENTS
# ============================================================

def render_form_badges(form_list):
    """Render W/D/L form as colored badges"""
    badges = []
    for f in form_list[-6:]:
        if f == 'W':
            badges.append("🟢")
        elif f == 'D':
            badges.append("🟡")
        elif f == 'L':
            badges.append("🔴")
        else:
            badges.append("⚪")
    return " ".join(badges)


def render_match_card(match, idx):
    """Render a match as a clickable card"""
    home_team = match.get('home_team', 'Unknown')
    away_team = match.get('away_team', 'Unknown')
    competition = match.get('competition', 'La Liga')
    commence_time = match.get('commence_time', '')
    
    # Parse time
    try:
        dt = datetime.fromisoformat(commence_time.replace('Z', '+00:00'))
        time_str = dt.strftime('%a %d %b, %H:%M')
    except Exception:
        time_str = 'TBD'
    
    # Get odds
    outcomes, bookmaker = get_best_bookmaker_odds(match)
    odds_h, odds_d, odds_a = '-', '-', '-'
    if outcomes:
        for o in outcomes:
            if o['name'] == home_team:
                odds_h = f"{o['price']:.2f}"
            elif o['name'] == away_team:
                odds_a = f"{o['price']:.2f}"
            else:
                odds_d = f"{o['price']:.2f}"
    
    # Check if Real Madrid
    is_rm = 'Real Madrid' in home_team or 'Real Madrid' in away_team
    comp_badge = "🏆" if competition == "Champions League" else "🇪🇸"
    
    card_class = "match-card-gold" if is_rm else "match-card"
    rm_star = " ⭐" if is_rm else ""
    
    return {
        'home_team': home_team,
        'away_team': away_team,
        'competition': competition,
        'comp_badge': comp_badge,
        'time_str': time_str,
        'odds_h': odds_h,
        'odds_d': odds_d,
        'odds_a': odds_a,
        'bookmaker': bookmaker or 'N/A',
        'is_rm': is_rm,
        'rm_star': rm_star,
    }


# ============================================================
# MAIN APP
# ============================================================

def main():
    # Initialize session state
    if 'matches' not in st.session_state:
        st.session_state.matches = []
    if 'selected_match' not in st.session_state:
        st.session_state.selected_match = None
    if 'bets' not in st.session_state:
        st.session_state.bets = []
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    
    # ---- SIDEBAR ----
    with st.sidebar:
        st.title("⚙️ Settings")
        st.markdown("---")
        
        # Fetch button
        if st.button("🔄 Fetch Matches", use_container_width=True, type="primary"):
            with st.spinner("Fetching live odds..."):
                matches = fetch_odds()
                st.session_state.matches = matches
                st.session_state.selected_match = None
                st.session_state.data_loaded = True
            st.success(f"✅ Found {len(matches)} matches!")
        
        st.markdown("---")
        st.markdown("### 📊 Bet Tracker")
        
        # Bet tracker form
        with st.expander("📝 Log a Bet"):
            bet_match = st.text_input("Match", placeholder="e.g. Real Madrid vs Barcelona")
            bet_type = st.selectbox("Bet Type", [
                "Match Result", "Over 2.5 Goals", "BTTS",
                "Over 9.5 Corners", "Over 3.5 Cards", "Combo"
            ])
            bet_odds = st.number_input("Odds", min_value=1.01, value=1.80, step=0.01)
            bet_stake = st.number_input("Stake (€)", min_value=0.50, value=1.00, step=0.50)
            bet_result = st.selectbox("Result", ["Pending", "Won", "Lost"])
            
            if st.button("💾 Save Bet", use_container_width=True):
                st.session_state.bets.append({
                    'match': bet_match,
                    'type': bet_type,
                    'odds': bet_odds,
                    'stake': bet_stake,
                    'result': bet_result,
                    'date': datetime.now().strftime('%Y-%m-%d %H:%M')
                })
                st.success("Bet logged! ✅")
        
        # Bet stats
        if st.session_state.bets:
            bets_df = pd.DataFrame(st.session_state.bets)
            total_bets = len(bets_df)
            wins = len(bets_df[bets_df['result'] == 'Won'])
            losses = len(bets_df[bets_df['result'] == 'Lost'])
            pending = len(bets_df[bets_df['result'] == 'Pending'])
            
            total_staked = bets_df['stake'].sum()
            total_returned = bets_df[bets_df['result'] == 'Won'].apply(
                lambda x: x['stake'] * x['odds'], axis=1
            ).sum() if wins > 0 else 0
            profit = total_returned - total_staked
            roi = (profit / total_staked * 100) if total_staked > 0 else 0
            win_rate = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0
            
            st.markdown("### 📈 Stats")
            col1, col2 = st.columns(2)
            col1.metric("Total Bets", total_bets)
            col2.metric("Win Rate", f"{win_rate:.0f}%")
            
            col1, col2 = st.columns(2)
            col1.metric("Wins", f"🟢 {wins}")
            col2.metric("Losses", f"🔴 {losses}")
            
            st.metric("Profit/Loss", f"€{profit:.2f}", 
                      delta=f"ROI: {roi:.1f}%",
                      delta_color="normal" if profit >= 0 else "inverse")
            
            if pending > 0:
                st.info(f"⏳ {pending} pending bet(s)")
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        ML-powered bet builder using:
        - 🌲 Random Forest (200 trees)
        - 📈 Gradient Boosting (150 trees)
        - 📊 10 years La Liga data
        - 📡 Live odds from The Odds API
        """)
    
    # ---- MAIN AREA ----
    st.title("⚽ La Liga Bet Builder")
    st.caption("ML-powered predictions for La Liga & Champions League")
    
    # Load data on first run
    df, seasons = load_historical_data()
    
    if len(df) > 0:
        rf_model, gb_model, feature_names, rf_acc, gb_acc, n_samples, feat_names = train_models(df)
    else:
        rf_model, gb_model = None, None
        rf_acc, gb_acc, n_samples = 0, 0, 0
        feat_names = []
    
    # Model details expander
    with st.expander("🧠 Model Details"):
        if len(df) > 0:
            col1, col2, col3 = st.columns(3)
            col1.metric("Training Samples", f"{n_samples:,}")
            col2.metric("RF Accuracy", f"{rf_acc*100:.1f}%")
            col3.metric("GB Accuracy", f"{gb_acc*100:.1f}%")
            
            st.markdown(f"**Seasons loaded:** {len(seasons)} ({', '.join(seasons[:5])}...)")
            st.markdown(f"**Total matches in DB:** {len(df):,}")
            st.markdown(f"**Features used ({len(feat_names)}):**")
            st.code(", ".join(feat_names) if feat_names else "N/A")
        else:
            st.warning("No data loaded yet.")
    
    # ---- TABS ----
    tab1, tab2 = st.tabs(["🎯 Match Bet Builder", "⚡ All Matches Quick Picks"])
    
    # ============ TAB 1: MATCH BET BUILDER ============
    with tab1:
        if not st.session_state.matches:
            st.info("👆 Click **🔄 Fetch Matches** in the sidebar to load live odds.")
            
            # Auto-fetch on first load
            if not st.session_state.data_loaded:
                if st.button("🚀 Auto-Load Matches", type="primary"):
                    with st.spinner("Fetching live odds..."):
                        matches = fetch_odds()
                        st.session_state.matches = matches
                        st.session_state.data_loaded = True
                    st.rerun()
        else:
            # Show match selection
            st.markdown("### 📋 Select a Match")
            
            matches = st.session_state.matches
            
            # Group by competition
            la_liga_matches = [m for m in matches if m.get('competition') == 'La Liga']
            ucl_matches = [m for m in matches if m.get('competition') == 'Champions League']
            
            # Display La Liga matches
            if la_liga_matches:
                st.markdown("#### 🇪🇸 La Liga")
                cols_per_row = 2
                for i in range(0, len(la_liga_matches), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(la_liga_matches):
                            match = la_liga_matches[i + j]
                            card = render_match_card(match, i + j)
                            with col:
                                with st.container(border=True):
                                    # Gold background for RM
                                    if card['is_rm']:
                                        st.markdown(f"⭐ **{card['home_team']}** vs **{card['away_team']}** ⭐")
                                    else:
                                        st.markdown(f"**{card['home_team']}** vs **{card['away_team']}**")
                                    
                                    st.caption(f"{card['comp_badge']} {card['competition']} • {card['time_str']}")
                                    
                                    c1, c2, c3 = st.columns(3)
                                    c1.metric("H", card['odds_h'])
                                    c2.metric("D", card['odds_d'])
                                    c3.metric("A", card['odds_a'])
                                    
                                    st.caption(f"📚 {card['bookmaker']}")
                                    
                                    if st.button(
                                        "🎯 Analyze", 
                                        key=f"la_{i+j}",
                                        use_container_width=True
                                    ):
                                        st.session_state.selected_match = match
                                        st.rerun()
            
            # Display UCL matches
            if ucl_matches:
                st.markdown("#### 🏆 Champions League")
                cols_per_row = 2
                for i in range(0, len(ucl_matches), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(ucl_matches):
                            match = ucl_matches[i + j]
                            card = render_match_card(match, i + j)
                            with col:
                                with st.container(border=True):
                                    if card['is_rm']:
                                        st.markdown(f"⭐ **{card['home_team']}** vs **{card['away_team']}** ⭐")
                                    else:
                                        st.markdown(f"**{card['home_team']}** vs **{card['away_team']}**")
                                    
                                    st.caption(f"{card['comp_badge']} {card['competition']} • {card['time_str']}")
                                    
                                    c1, c2, c3 = st.columns(3)
                                    c1.metric("H", card['odds_h'])
                                    c2.metric("D", card['odds_d'])
                                    c3.metric("A", card['odds_a'])
                                    
                                    st.caption(f"📚 {card['bookmaker']}")
                                    
                                    if st.button(
                                        "🎯 Analyze",
                                        key=f"ucl_{i+j}",
                                        use_container_width=True
                                    ):
                                        st.session_state.selected_match = match
                                        st.rerun()
            
            if not la_liga_matches and not ucl_matches:
                st.warning("No matches found. The API may have no upcoming fixtures right now.")
            
            # ---- SELECTED MATCH ANALYSIS ----
            if st.session_state.selected_match:
                st.markdown("---")
                match = st.session_state.selected_match
                home = match['home_team']
                away = match['away_team']
                comp = match.get('competition', 'La Liga')
                
                st.markdown(f"## 🎯 {home} vs {away}")
                st.caption(f"{'🏆' if comp == 'Champions League' else '🇪🇸'} {comp}")
                
                if st.button("← Back to matches"):
                    st.session_state.selected_match = None
                    st.rerun()
                
                # Calculate predictions
                predictions = calculate_match_predictions(df, rf_model, gb_model, home, away)
                
                # Get odds for comparison
                outcomes, bookmaker = get_best_bookmaker_odds(match)
                market_odds = {'H': 0, 'D': 0, 'A': 0}
                if outcomes:
                    for o in outcomes:
                        if o['name'] == home:
                            market_odds['H'] = o['price']
                        elif o['name'] == away:
                            market_odds['A'] = o['price']
                        else:
                            market_odds['D'] = o['price']
                
                # ---- HISTORICAL STATS ----
                st.markdown("### 📊 Historical Stats")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**{home}**")
                    home_stats = predictions['home_stats']
                    st.markdown(f"Form: {render_form_badges(home_stats['form'])}")
                    st.metric("Home Win Rate", f"{home_stats['home_win_rate']*100:.0f}%")
                    st.metric("Avg Goals (H)", f"{home_stats['avg_goals_scored_home']:.1f}")
                    st.metric("Avg Corners (H)", f"{home_stats['avg_corners_home']:.1f}")
                
                with col2:
                    st.markdown(f"**{away}**")
                    away_stats = predictions['away_stats']
                    st.markdown(f"Form: {render_form_badges(away_stats['form'])}")
                    st.metric("Away Win Rate", f"{away_stats['away_win_rate']*100:.0f}%")
                    st.metric("Avg Goals (A)", f"{away_stats['avg_goals_scored_away']:.1f}")
                    st.metric("Avg Corners (A)", f"{away_stats['avg_corners_away']:.1f}")
                
                # Head to Head
                h2h = get_head_to_head(df, home, away)
                if h2h['matches'] > 0:
                    st.markdown(f"**Head to Head** (last {h2h['matches']} meetings)")
                    c1, c2, c3 = st.columns(3)
                    c1.metric(home, h2h['team1_wins'])
                    c2.metric("Draws", h2h['draws'])
                    c3.metric(away, h2h['team2_wins'])
                
                # ---- PREDICTION MARKETS ----
                st.markdown("### 🎰 Prediction Markets")
                
                # Market 1: Match Result
                with st.container(border=True):
                    st.markdown("#### ⚽ Match Result (1X2)")
                    mr = predictions['match_result']
                    
                    c1, c2, c3 = st.columns(3)
                    
                    # Determine value bet
                    best_value = None
                    best_edge = 0
                    for outcome, label, prob in [('H', home, mr['home']), ('D', 'Draw', mr['draw']), ('A', away, mr['away'])]:
                        if market_odds[outcome] > 0:
                            implied_prob = 1 / market_odds[outcome]
                            edge = (prob - implied_prob) * 100
                            if edge > best_edge:
                                best_edge = edge
                                best_value = outcome
                    
                    with c1:
                        prefix = "🟢 " if best_value == 'H' else ""
                        st.metric(f"{prefix}{home}", f"{mr['home']*100:.0f}%",
                                 delta=f"Odds: {market_odds['H']:.2f}" if market_odds['H'] > 0 else None)
                    with c2:
                        prefix = "🟢 " if best_value == 'D' else ""
                        st.metric(f"{prefix}Draw", f"{mr['draw']*100:.0f}%",
                                 delta=f"Odds: {market_odds['D']:.2f}" if market_odds['D'] > 0 else None)
                    with c3:
                        prefix = "🟢 " if best_value == 'A' else ""
                        st.metric(f"{prefix}{away}", f"{mr['away']*100:.0f}%",
                                 delta=f"Odds: {market_odds['A']:.2f}" if market_odds['A'] > 0 else None)
                    
                    if best_value and best_edge > 0:
                        st.success(f"💎 **Value Bet:** {'Home' if best_value == 'H' else 'Draw' if best_value == 'D' else 'Away'} — Edge: +{best_edge:.1f}%")
                
                # Market 2-6 in a 2-column grid
                markets_data = [
                    ("⚽ Over 2.5 Goals", predictions['over_25'], f"Expected: {predictions['expected_goals']:.1f} goals"),
                    ("🤝 Both Teams to Score", predictions['btts'], "BTTS Yes"),
                    ("🔄 Over 9.5 Corners", predictions['over_corners'], f"Expected: {predictions['expected_corners']:.1f} corners"),
                    ("🟨 Over 3.5 Cards", predictions['over_cards'], f"Expected: {predictions['expected_cards']:.1f} cards"),
                    ("🎯 Over 4.5 Shots on Target", predictions['over_sot'], f"Expected: {predictions['expected_sot']:.1f} SOT"),
                ]
                
                col1, col2 = st.columns(2)
                for idx, (title, prob, detail) in enumerate(markets_data):
                    conf, emoji = get_confidence(prob)
                    est_odds = min(5.0, max(1.10, 1 / prob)) if prob > 0.05 else 10.0
                    
                    target_col = col1 if idx % 2 == 0 else col2
                    with target_col:
                        with st.container(border=True):
                            st.markdown(f"**{title}**")
                            c1, c2 = st.columns([2, 1])
                            c1.metric("Probability", f"{prob*100:.0f}%")
                            c2.markdown(f"\n\n{emoji} **{conf}**")
                            st.caption(f"{detail} • Est. odds: {est_odds:.2f}")
                
                # ---- COMBO BUILDER ----
                st.markdown("### 🏗️ Combo Builder")
                
                # Collect all market legs
                all_legs = []
                
                # Match result - pick the highest probability
                mr_best = max(mr.items(), key=lambda x: x[1])
                mr_label = {'home': f"{home} Win", 'draw': 'Draw', 'away': f"{away} Win"}
                all_legs.append({
                    'name': f"Match Result: {mr_label[mr_best[0]]}",
                    'prob': mr_best[1],
                    'odds': min(5.0, max(1.10, 1 / mr_best[1])) if mr_best[1] > 0.05 else 10.0
                })
                
                for title, prob, _ in markets_data:
                    est_odds = min(5.0, max(1.10, 1 / prob)) if prob > 0.05 else 10.0
                    all_legs.append({
                        'name': title,
                        'prob': prob,
                        'odds': est_odds
                    })
                
                # Sort by confidence (probability)
                all_legs_sorted = sorted(all_legs, key=lambda x: x['prob'], reverse=True)
                
                # Safe 3-Leg Combo
                col1, col2 = st.columns(2)
                
                with col1:
                    with st.container(border=True):
                        st.markdown("### 🎯 Safe 3-Leg Combo")
                        safe_legs = all_legs_sorted[:3]
                        combined_prob = 1.0
                        combined_odds = 1.0
                        
                        for leg in safe_legs:
                            conf, emoji = get_confidence(leg['prob'])
                            st.markdown(f"{emoji} **{leg['name']}** — {leg['prob']*100:.0f}% (@ {leg['odds']:.2f})")
                            combined_prob *= leg['prob']
                            combined_odds *= leg['odds']
                        
                        st.markdown("---")
                        st.metric("Combined Odds", f"{combined_odds:.2f}")
                        st.metric("€1 Returns", f"€{combined_odds:.2f}")
                        st.caption(f"Combined probability: {combined_prob*100:.1f}%")
                
                with col2:
                    with st.container(border=True):
                        st.markdown("### 🔥 High Risk 5-Leg Combo")
                        risk_legs = all_legs_sorted[:5] if len(all_legs_sorted) >= 5 else all_legs_sorted
                        combined_prob = 1.0
                        combined_odds = 1.0
                        
                        for leg in risk_legs:
                            conf, emoji = get_confidence(leg['prob'])
                            st.markdown(f"{emoji} **{leg['name']}** — {leg['prob']*100:.0f}% (@ {leg['odds']:.2f})")
                            combined_prob *= leg['prob']
                            combined_odds *= leg['odds']
                        
                        st.markdown("---")
                        st.metric("Combined Odds", f"{combined_odds:.2f}")
                        st.metric("€1 Returns", f"€{combined_odds:.2f}")
                        st.caption(f"Combined probability: {combined_prob*100:.1f}%")
    
    # ============ TAB 2: ALL MATCHES QUICK PICKS ============
    with tab2:
        if not st.session_state.matches:
            st.info("👆 Click **🔄 Fetch Matches** in the sidebar to load live odds.")
        else:
            st.markdown("### ⚡ Quick Picks - All Matches")
            st.caption("Lazy matchday overview with safe & risk picks for every fixture")
            
            for match in st.session_state.matches:
                home = match['home_team']
                away = match['away_team']
                comp = match.get('competition', 'La Liga')
                comp_badge = "🏆" if comp == "Champions League" else "🇪🇸"
                
                is_rm = 'Real Madrid' in home or 'Real Madrid' in away
                
                # Get predictions
                preds = calculate_match_predictions(df, rf_model, gb_model, home, away)
                
                # Get odds
                outcomes, bookmaker = get_best_bookmaker_odds(match)
                
                with st.container(border=True):
                    # Header
                    header = f"{'⭐ ' if is_rm else ''}{comp_badge} **{home}** vs **{away}**{'  ⭐' if is_rm else ''}"
                    st.markdown(header)
                    
                    # Collect all legs for this match
                    match_legs = []
                    
                    mr = preds['match_result']
                    mr_best = max(mr.items(), key=lambda x: x[1])
                    mr_label = {'home': f"{home} Win", 'draw': 'Draw', 'away': f"{away} Win"}
                    match_legs.append({
                        'name': f"Result: {mr_label[mr_best[0]]}",
                        'prob': mr_best[1],
                        'odds': min(5.0, max(1.10, 1 / mr_best[1])) if mr_best[1] > 0.05 else 10.0
                    })
                    
                    markets = [
                        ("O2.5 Goals", preds['over_25']),
                        ("BTTS Yes", preds['btts']),
                        ("O9.5 Corners", preds['over_corners']),
                        ("O3.5 Cards", preds['over_cards']),
                        ("O4.5 SOT", preds['over_sot']),
                    ]
                    
                    for name, prob in markets:
                        est_odds = min(5.0, max(1.10, 1 / prob)) if prob > 0.05 else 10.0
                        match_legs.append({'name': name, 'prob': prob, 'odds': est_odds})
                    
                    match_legs_sorted = sorted(match_legs, key=lambda x: x['prob'], reverse=True)
                    
                    col1, col2 = st.columns(2)
                    
                    # Safe Pick (top 3)
                    with col1:
                        safe = match_legs_sorted[:3]
                        safe_odds = np.prod([l['odds'] for l in safe])
                        safe_prob = np.prod([l['prob'] for l in safe])
                        
                        picks_str = " + ".join([f"{l['name']}" for l in safe])
                        st.markdown(f"🟢 **Safe Pick** @ {safe_odds:.2f}")
                        st.caption(picks_str)
                        st.caption(f"Prob: {safe_prob*100:.1f}% • €1→€{safe_odds:.2f}")
                    
                    # Risk Pick (top 5)
                    with col2:
                        risk = match_legs_sorted[:5] if len(match_legs_sorted) >= 5 else match_legs_sorted
                        risk_odds = np.prod([l['odds'] for l in risk])
                        risk_prob = np.prod([l['prob'] for l in risk])
                        
                        picks_str = " + ".join([f"{l['name']}" for l in risk])
                        st.markdown(f"🔴 **High Risk** @ {risk_odds:.2f}")
                        st.caption(picks_str)
                        st.caption(f"Prob: {risk_prob*100:.1f}% • €1→€{risk_odds:.2f}")
    
    # ---- FOOTER ----
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 20px; opacity: 0.7;'>
        <p>⚠️ <strong>Responsible Gambling Disclaimer</strong></p>
        <p style='font-size: 0.8rem;'>
            This tool is for educational and entertainment purposes only. 
            Gambling involves risk and you should never bet more than you can afford to lose.
            Past performance does not guarantee future results. ML predictions are probabilistic estimates, not certainties.
            If you feel you have a gambling problem, please seek help at <a href="https://www.begambleaware.org">BeGambleAware.org</a>.
            18+ only. Please gamble responsibly.
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
