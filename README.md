# ⚽ La Liga + Champions League Bet Builder

A beautiful, mobile-friendly Streamlit web app that uses Machine Learning to generate football betting predictions for La Liga and Champions League matches.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange)

## 🚀 Features

- **ML-Powered Predictions**: Random Forest (200 trees) + Gradient Boosting (150 trees) ensemble trained on 10 years of La Liga data
- **Live Odds**: Real-time odds from The Odds API (bet365, William Hill, Paddy Power, etc.)
- **6 Prediction Markets**: Match Result, Over/Under 2.5 Goals, BTTS, Corners, Cards, Shots on Target
- **Combo Builder**: Auto-generated Safe 3-Leg and High Risk 5-Leg accumulators
- **Quick Picks**: Instant overview of all matches with recommended bets
- **Bet Tracker**: Log your bets and track P&L, win rate, and ROI
- **Historical Stats**: Team form, head-to-head records, scoring averages
- **Mobile-Friendly**: Dark theme with responsive layout
- **Real Madrid Highlighting**: Gold-themed cards for Los Blancos matches ⭐

## 📦 Installation

### Local Development

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/la-liga-bet-builder.git
cd la-liga-bet-builder

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

### 🌐 Deploy to Streamlit Cloud (Free)

1. **Push to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - La Liga Bet Builder"
   git remote add origin https://github.com/YOUR_USERNAME/la-liga-bet-builder.git
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click "New app"
   - Select your GitHub repo
   - Set `app.py` as the main file
   - Click "Deploy"

3. **Done!** Your app will be live at `https://YOUR_APP.streamlit.app`

## 🎯 How It Works

### Data Pipeline
1. Downloads 10 seasons (2015-2025) of La Liga match data from football-data.co.uk
2. Engineers 16 features per match (goals, shots, corners, cards, win rates, attack vs defense metrics)
3. Trains a dual-model ensemble:
   - **Random Forest** (200 estimators): Good at capturing non-linear relationships
   - **Gradient Boosting** (150 estimators): Excels at sequential pattern learning
4. Predictions are averaged (50/50 ensemble) for robust estimates

### Prediction Markets
| Market | Method |
|--------|--------|
| Match Result (1X2) | ML ensemble probability |
| Over 2.5 Goals | Historical rate + expected goals adjustment |
| Both Teams to Score | Historical BTTS rate for both teams |
| Over 9.5 Corners | Historical average corners vs threshold |
| Over 3.5 Cards | Historical average cards vs threshold |
| Over 4.5 SOT | Historical average shots on target vs threshold |

### Value Detection
The app compares ML-predicted probabilities against bookmaker-implied probabilities to identify **value bets** — situations where the model believes an outcome is more likely than the odds suggest.

### Confidence Levels
- 🟢 **HIGH**: Probability > 65%
- 🟡 **MEDIUM**: Probability 55-65%
- 🔴 **LOW**: Probability < 55%

## 📊 Bookmaker Priority

The app fetches odds from multiple bookmakers and displays the best available in this priority order:
1. bet365
2. William Hill
3. Paddy Power
4. Unibet EU
5. Betway
6. 888sport
7. First available fallback

## 🏗️ Project Structure

```
la-liga-bet-builder/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## ⚙️ Configuration

The app comes pre-configured with:
- **API Key**: The Odds API key (baked in)
- **Sports**: La Liga + Champions League
- **Regions**: UK + EU odds
- **Markets**: Head-to-head (1X2)

## 📱 Mobile Experience

The app is fully responsive with:
- Stacked columns on mobile
- Touch-friendly buttons
- Readable metric cards
- Swipeable tabs

## ⚠️ Disclaimer

This tool is for **educational and entertainment purposes only**. Gambling involves risk and you should never bet more than you can afford to lose. Past performance does not guarantee future results. ML predictions are probabilistic estimates, not certainties.

If you feel you have a gambling problem, please seek help at [BeGambleAware.org](https://www.begambleaware.org).

**18+ only. Please gamble responsibly.**

## 📄 License

MIT License - Use freely, modify as you wish.

## 🙏 Credits

- Historical data: [football-data.co.uk](https://www.football-data.co.uk/)
- Live odds: [The Odds API](https://the-odds-api.com/)
- Framework: [Streamlit](https://streamlit.io/)
- ML: [scikit-learn](https://scikit-learn.org/)
