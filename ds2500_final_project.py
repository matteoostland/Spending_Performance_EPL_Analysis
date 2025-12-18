# import libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# load .csv files
df_elo = pd.read_csv("EloRatings.csv")
df_transfers = pd.read_csv("transfers.csv")

# convert to datetime and filter EPL clubs for 2010-2020
df_elo['date'] = pd.to_datetime(df_elo['date'])
filters = (df_elo['date'].dt.year >= 2010) & (df_elo['date'].dt.year <= 2020) & (df_elo['country'] == 'ENG')
elo_filtered = df_elo[filters].copy()

df_transfers['transfer_date'] = pd.to_datetime(df_transfers['transfer_date'], errors='coerce')
df_transfers['year'] = df_transfers['transfer_date'].dt.year
transfers_filtered = df_transfers[(df_transfers['year'] >= 2010) & (df_transfers['year'] <= 2020)].copy()

# save and export filtered dataframes for reduced dataset
sampled_elo_df = elo_filtered.sample(n=1000)
sampled_transfers_df = transfers_filtered.sample(n=1000)
sampled_elo_df.to_csv('elo.csv')  
sampled_transfers_df.to_csv("player_transfers.csv")

# define EPL clubs for each season
premier_league_seasons = {
    '2010-11': ['Arsenal', 'Aston Villa', 'Birmingham', 'Blackburn', 'Blackpool', 'Bolton',
                'Chelsea', 'Everton', 'Fulham', 'Liverpool', 'Man City', 'Man United',
                'Newcastle', 'Stoke', 'Sunderland', 'Tottenham', 'West Brom', 'West Ham',
                'Wigan', 'Wolves'],
    '2011-12': ['Arsenal', 'Aston Villa', 'Blackburn', 'Bolton', 'Chelsea', 'Everton',
                'Fulham', 'Liverpool', 'Man City', 'Man United', 'Newcastle', 'Norwich',
                'QPR', 'Stoke', 'Sunderland', 'Swansea', 'Tottenham', 'West Brom',
                'Wigan', 'Wolves'],
    '2012-13': ['Arsenal', 'Aston Villa', 'Chelsea', 'Everton', 'Fulham', 'Liverpool',
                'Man City', 'Man United', 'Newcastle', 'Norwich', 'QPR', 'Reading',
                'Southampton', 'Stoke', 'Sunderland', 'Swansea', 'Tottenham', 'West Brom',
                'West Ham', 'Wigan'],
    '2013-14': ['Arsenal', 'Aston Villa', 'Cardiff', 'Chelsea', 'Crystal Palace', 'Everton',
                'Fulham', 'Hull', 'Liverpool', 'Man City', 'Man United', 'Newcastle',
                'Norwich', 'Southampton', 'Stoke', 'Sunderland', 'Swansea', 'Tottenham',
                'West Brom', 'West Ham'],
    '2014-15': ['Arsenal', 'Aston Villa', 'Burnley', 'Chelsea', 'Crystal Palace', 'Everton',
                'Hull', 'Leicester', 'Liverpool', 'Man City', 'Man United', 'Newcastle',
                'QPR', 'Southampton', 'Stoke', 'Sunderland', 'Swansea', 'Tottenham',
                'West Brom', 'West Ham'],
    '2015-16': ['Arsenal', 'Aston Villa', 'Bournemouth', 'Chelsea', 'Crystal Palace', 'Everton',
                'Leicester', 'Liverpool', 'Man City', 'Man United', 'Newcastle', 'Norwich',
                'Southampton', 'Stoke', 'Sunderland', 'Swansea', 'Tottenham', 'Watford',
                'West Brom', 'West Ham'],
    '2016-17': ['Arsenal', 'Bournemouth', 'Burnley', 'Chelsea', 'Crystal Palace', 'Everton',
                'Hull', 'Leicester', 'Liverpool', 'Man City', 'Man United', 'Middlesbrough',
                'Southampton', 'Stoke', 'Sunderland', 'Swansea', 'Tottenham', 'Watford',
                'West Brom', 'West Ham'],
    '2017-18': ['Arsenal', 'Bournemouth', 'Brighton', 'Burnley', 'Chelsea', 'Crystal Palace',
                'Everton', 'Huddersfield', 'Leicester', 'Liverpool', 'Man City', 'Man United',
                'Newcastle', 'Southampton', 'Stoke', 'Swansea', 'Tottenham', 'Watford',
                'West Brom', 'West Ham'],
    '2018-19': ['Arsenal', 'Bournemouth', 'Brighton', 'Burnley', 'Cardiff', 'Chelsea',
                'Crystal Palace', 'Everton', 'Fulham', 'Huddersfield', 'Leicester', 'Liverpool',
                'Man City', 'Man United', 'Newcastle', 'Southampton', 'Tottenham', 'Watford',
                'West Ham', 'Wolves'],
    '2019-20': ['Arsenal', 'Aston Villa', 'Bournemouth', 'Brighton', 'Burnley', 'Chelsea',
                'Crystal Palace', 'Everton', 'Leicester', 'Liverpool', 'Man City', 'Man United',
                'Newcastle', 'Norwich', 'Sheffield United', 'Southampton', 'Tottenham', 'Watford',
                'West Ham', 'Wolves']
}

# count seasons in the EPL per club
seasons_per_club = {}
for season, clubs in premier_league_seasons.items():
    for club in clubs:
        if club not in seasons_per_club:
            seasons_per_club[club] = 0
        seasons_per_club[club] += 1

# filter clubs with 8+ seasons
clubs_8plus = [club for club, count in seasons_per_club.items() if count >= 8]
clubs_8plus.sort(key=lambda x: seasons_per_club[x], reverse=True)

# get season snapshots twice a month for clubs with 8+ seasons
season_snapshots = {}
for season, clubs in premier_league_seasons.items():
    year = int('20' + season.split('-')[1])
    season_end_dates = elo_filtered[(elo_filtered['date'].dt.year == year) &
                                   (elo_filtered['date'].dt.month.isin([5, 6]))]['date'].unique()
    if len(season_end_dates) > 0:
        snapshot_date = max(season_end_dates)
        snapshot = elo_filtered[elo_filtered['date'] == snapshot_date]
        pl_snapshot = snapshot[snapshot['club'].isin(clubs)]
        season_snapshots[season] = {
            'date': snapshot_date,
            'data': pl_snapshot.sort_values('elo', ascending=False)}

# calculate average Elo for 8+ season clubs
all_season_data = []
for season, snapshot in season_snapshots.items():
    for _, row in snapshot['data'].iterrows():
        if row['club'] in clubs_8plus:
            all_season_data.append({
                'season': season,
                'club': row['club'],
                'elo': row['elo']})
            

"""
Visualization 1: Line graph of elo over time 
"""
# set up plot parameters and size ratios
fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(3, 2, height_ratios=[7, 2, 1], hspace=0.3, wspace=0.25)
ax1 = fig.add_subplot(gs[0, :])

# plot evolution lines
for club in clubs_8plus:
    club_data = elo_filtered[elo_filtered['club'] == club].sort_values('date')
    if len(club_data) > 0:
        ax1.plot(club_data['date'], club_data['elo'],
                label=f"{club} ({seasons_per_club[club]} seasons)",
                linewidth=1.5, alpha=0.7)

# titles
ax1.set_title('Elo Ratings Over Time - Clubs with 8+ Premier League Seasons (2010-2020)',
             fontsize=14, fontweight='bold')
ax1.set_xlabel('Year', fontsize=12)
ax1.set_ylabel('Elo Rating', fontsize=12)
ax1.legend(bbox_to_anchor=(1, 1), loc='best', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(1300, 2200)

"""
Visualation 2: Bar chart of net spending of clubs 
"""

# redefine club names for transfer dataset 
all_8plus_clubs = ['Arsenal', 'Chelsea', 'Everton', 'Liverpool', 'Man City', 'Man Utd', 
                    'Tottenham', 'Stoke', 'West Ham', 'Southampton', 'Swansea', 
                    'Sunderland', 'Crystal Palace', 'West Brom', 'Newcastle']

# dictionary to convert names between the two dqtasets 
clubs_data = {
    # club name in transfers : club name in elo dataset 
    'Arsenal': 'Arsenal',
    'Chelsea': 'Chelsea',
    'Everton': 'Everton',
    'Liverpool': 'Liverpool',
    'Man City': 'Man City',
    'Man Utd': 'Man United',  
    'Tottenham': 'Tottenham',
    'Stoke': 'Stoke',
    'West Ham': 'West Ham',
    'Southampton': 'Southampton',
    'Swansea': 'Swansea',
    'Sunderland': 'Sunderland',
    'Crystal Palace': 'Crystal Palace',
    'West Brom': 'West Brom',
    'Newcastle': 'Newcastle'
}

# calculate net spending for each club
net_spending = {}
for transfer_name, elo_name in clubs_data.items():
    # purchases
    purchases = transfers_filtered[
        (transfers_filtered['to_club_name'] == transfer_name) &
        (transfers_filtered['transfer_fee'] > 0)
    ]['transfer_fee'].sum() / 1000000

    # sales
    sales = transfers_filtered[
        (transfers_filtered['from_club_name'] == transfer_name) &
        (transfers_filtered['transfer_fee'] > 0)
    ]['transfer_fee'].sum() / 1000000

    # net spending 
    net_spending[elo_name] = purchases - sales

# sort by net spending 
sorted_clubs = sorted(net_spending.items(), key=lambda x: x[1], reverse=True)
clubs_sorted = [club for club, _ in sorted_clubs]
values_sorted = [value for _, value in sorted_clubs]

# create the bar chart
fig, ax2 = plt.subplots(figsize=(14, 10))
bars = ax2.bar(range(len(clubs_sorted)), values_sorted, edgecolor='black', linewidth=1.5)

# customize the plot
ax2.set_xticks(range(len(clubs_sorted)))
ax2.set_xticklabels(clubs_sorted, rotation=45, ha='right', fontsize=11)
ax2.set_ylabel('Net Spending (€ millions)', fontsize=12, fontweight='bold')
ax2.set_title('Premier League Net Spending 2010-2020\n(Clubs with 8+ Seasons)',
            fontsize=14, fontweight='bold')

# add horizontal line at zero to differentiate positive and negative spending
ax2.axhline(y=0, color='black', linestyle='-', linewidth=1.5)

# add value labels on bars
for i, (bar, value) in enumerate(zip(bars, values_sorted)):
    height = bar.get_height()
    label_y = height + 15 if height > 0 else height - 15
    ax2.text(bar.get_x() + bar.get_width()/2., label_y,
            f'€{value:.0f}M',
            ha='center',
            va='bottom' if height > 0 else 'top',
            fontsize=9,
            fontweight='bold')

# customize plot 
ax2.yaxis.grid(True, linestyle='--', alpha=0.3)
ax2.set_axisbelow(True)
y_min = min(values_sorted) - 50
y_max = max(values_sorted) + 50
ax2.set_ylim(y_min, y_max)

plt.tight_layout()
plt.show()

"""
Visualization 3: Scatterplot of average elo rating and total net spending 
"""

# check actual Elo club names for English clubs
english_elo = elo_filtered[elo_filtered['country'] == 'ENG']
elo_club_names = english_elo['club'].unique()

# calculate average Elo for each club (2010-2020)
elo_averages = {}
elo_end_period = {}
elo_max = {}
for transfer_name, elo_name in clubs_data.items():
    club_elo = english_elo[english_elo['club'] == elo_name]['elo']
    if len(club_elo) > 0:
        elo_averages[elo_name] = club_elo.mean()
        club_elo_2020 = english_elo[
            (english_elo['club'] == elo_name) &
            (english_elo['date'] >= '2020-01-01') &
            (english_elo['date'] <= '2020-12-31')]['elo']
        if len(club_elo_2020) > 0:
            elo_end_period[elo_name] = club_elo_2020.iloc[-1]
        elo_max[elo_name] = club_elo.max()

# create scatter plot data
scatter_data = []
for club in clubs_data.values():
    if club in net_spending and club in elo_averages:
        scatter_data.append({
            'club': club,
            'net_spend': net_spending[club],
            'avg_elo': elo_averages[club],
            'end_elo': elo_end_period.get(club, elo_averages[club]),
            'max_elo': elo_max[club]
        })

scatter_df = pd.DataFrame(scatter_data)

# create linear regression model
df_tr, df_te = train_test_split(scatter_df, test_size=0.2, random_state=2500)

x_tr = df_tr[["net_spend"]]
y_tr = df_tr["avg_elo"]
x_te = df_te[["net_spend"]]
y_te = df_te["avg_elo"]

model = LinearRegression()
model.fit(x_tr, y_tr)
y_tr_pred = model.predict(x_tr)
y_te_pred = model.predict(x_te)

w = model.coef_[0]
b = model.intercept_

# model performance metrics
mse_te = mean_squared_error(y_te, y_te_pred)
rmse_te = mse_te ** 0.5
r2_te = r2_score(y_te, y_te_pred)
pearsons_r = r2_te ** 0.5

# create the scatter plot
fig, axes = plt.subplots(1, 1, figsize=(16, 8))

ax3 = axes
x1 = scatter_df['net_spend']
y1 = scatter_df['avg_elo']
scatter1 = ax3.scatter(x1, y1, s=50, alpha=0.7)

# add club labels
for i, row in scatter_df.iterrows():
    ax3.annotate(row['club'],
                (row['net_spend'], row['avg_elo']),
                fontsize=9, ha='center', va='bottom',
                xytext=(0, 10), textcoords='offset points')
    
x_trend = np.linspace(scatter_df['net_spend'].min(), 
                      scatter_df['net_spend'].max(), 
                      100)
y_trend = model.predict(x_trend.reshape(-1, 1))

ax3.plot(x_trend, y_trend, 
         'r',  
         linewidth=2, 
         label=f'Trendline: y = {w:.2f}x + {b:.2f}')

# customize plot 
ax3.set_xlabel('Net Spending (€ millions)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Average Elo Rating (2010-2020)', fontsize=12, fontweight='bold')
ax3.set_title('Net Spending vs Average Elo Rating', fontsize=13, fontweight='bold')
ax3.legend(loc='best', fontsize=15)
ax3.grid(True, alpha=0.3)

# print model performance metrics
print("MSE:")
print(mse_te)
print("\nRMSE:")
print(rmse_te)
print("\nr^2:")
print(r2_te)
print("\npearsons r:")
print(pearsons_r)
