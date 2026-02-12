
import pandas as pd
import random
import time

def select_best_team():
    print("Loading predictions...")
    df = pd.read_csv("predictions.csv")
    
    # Filter for the latest Gameweek
    max_gw = df['GW'].max()
    print(f"Optimizing for Gameweek {max_gw}...")
    df = df[df['GW'] == max_gw].copy()
    
    # Clean data
    # Ensure value is numeric
    df['value'] = pd.to_numeric(df['value'], errors='coerce').fillna(1000) # Penalize unknown cost
    df['Predicted'] = pd.to_numeric(df['Predicted'], errors='coerce').fillna(0)
    
    print(f"Unique Gameweeks in predictions: {sorted(df['GW'].unique())}")
    
    # Map positions (FastAI Categorify: 1=DEF, 2=FWD, 3=GK, 4=MID typically alphabetical)
    # Check mapping logic based on typical alphabetical sort of (DEF, FWD, GK, MID)
    # 1: DEF
    # 2: FWD
    # 3: GK
    # 4: MID
    pos_map = {1: 'DEF', 2: 'FWD', 3: 'GK', 4: 'MID'}
    df['position'] = df['position'].map(pos_map)
    
    # Constraints
    BUDGET = 1000 # 100.0m
    max_team_players = 3
    
    # Helper to get valid formations
    # Min: 1 GK, 3 DEF, 2 MID, 1 FWD
    # Max: 1 GK, 5 DEF, 5 MID, 3 FWD
    # Total 11 starters.
    
    # Optimization Strategy: Randomized Hill Climbing
    # We want to select 15 players (2 GK, 5 DEF, 5 MID, 3 FWD)
    # Objective: Maximize sum of Predicted points for the "Best XI" subset of the 15.
    
    # Prepare player lists by position
    gks = df[df['position'] == 'GK'].sort_values('Predicted', ascending=False).to_dict('records')
    defs = df[df['position'] == 'DEF'].sort_values('Predicted', ascending=False).to_dict('records')
    mids = df[df['position'] == 'MID'].sort_values('Predicted', ascending=False).to_dict('records')
    fwds = df[df['position'] == 'FWD'].sort_values('Predicted', ascending=False).to_dict('records')
    
    all_players = gks + defs + mids + fwds
    print(f"Pool size: GK={len(gks)}, DEF={len(defs)}, MID={len(mids)}, FWD={len(fwds)}")
    
    def get_best_xi_score(squad):
        # squad is a list of 15 players
        # We need to pick 11 starters maximizing score validly
        # 1 GK
        # Rest 10: Min 3 DEF, 2 MID, 1 FWD
        
        s_gks = [p for p in squad if p['position'] == 'GK']
        s_defs = [p for p in squad if p['position'] == 'DEF']
        s_mids = [p for p in squad if p['position'] == 'MID']
        s_fwds = [p for p in squad if p['position'] == 'FWD']
        
        # Pick best GK
        starters = [max(s_gks, key=lambda x: x['Predicted'])]
        
        # Pick essential outfield (3 DEF, 2 MID, 1 FWD)
        s_defs.sort(key=lambda x: x['Predicted'], reverse=True)
        s_mids.sort(key=lambda x: x['Predicted'], reverse=True)
        s_fwds.sort(key=lambda x: x['Predicted'], reverse=True)
        
        starters.extend(s_defs[:3])
        starters.extend(s_mids[:2])
        starters.extend(s_fwds[:1])
        
        # Pool of remaining players for last 4 slots
        remaining = s_defs[3:] + s_mids[2:] + s_fwds[1:]
        remaining.sort(key=lambda x: x['Predicted'], reverse=True)
        
        # Add top 4 valid subs? No, just top 4 remaining.
        # But wait, formation limits: Max 5 DEF, 5 MID, 3 FWD.
        # We start with 1 GK, 3 DEF, 2 MID, 1 FWD.
        # We have 4 slots. 
        # Current counts: DEF=3, MID=2, FWD=1.
        # Max additions allowed: DEF+2, MID+3, FWD+2.
        
        count_def = 3
        count_mid = 2
        count_fwd = 1
        
        for p in remaining:
            if len(starters) == 11:
                break
            
            p_pos = p['position']
            if p_pos == 'DEF' and count_def < 5:
                starters.append(p)
                count_def += 1
            elif p_pos == 'MID' and count_mid < 5:
                starters.append(p)
                count_mid += 1
            elif p_pos == 'FWD' and count_fwd < 3:
                starters.append(p)
                count_fwd += 1
                
        return sum(p['Predicted'] for p in starters), starters

    def is_valid_squad(squad):
        # Check budget
        cost = sum(p['value'] for p in squad)
        if cost > BUDGET:
            return False
        
        # Check constraints (3 players per team)
        teams = {}
        for p in squad:
            t = p['team']
            teams[t] = teams.get(t, 0) + 1
            if teams[t] > max_team_players:
                return False
        return True

    # Initial Solution: Random valid or just top players?
    # Let's try to construct a greedy initial squad: Top 2 GK, Top 5 DEF... check budget.
    current_squad = []
    current_squad.extend(gks[:2])
    current_squad.extend(defs[:5])
    current_squad.extend(mids[:5])
    current_squad.extend(fwds[:3])
    
    # If over budget, downgrade cheapest/lowest score?
    # Simple fix: Randomly swap expensive for cheap until valid.
    print("Finding initial valid squad...")
    while not is_valid_squad(current_squad):
        # Pick random player to swap out (weighted by cost? Higher cost more likely to swap)
        # Just random for now
        idx = random.randint(0, 14)
        p_out = current_squad[idx]
        pos = p_out['position']
        
        # Pick random replacement from pool (cheaper preferably)
        if pos == 'GK': pool = gks
        elif pos == 'DEF': pool = defs
        elif pos == 'MID': pool = mids
        else: pool = fwds
        
        # Find cheaper
        cheaper_pool = [p for p in pool if p['value'] < p_out['value']]
        if cheaper_pool:
            p_in = random.choice(cheaper_pool)
            current_squad[idx] = p_in
        else:
            # Can't find cheaper? Just pick random others
            p_in = random.choice(pool)
            current_squad[idx] = p_in

    best_squad = current_squad[:]
    best_xi_score, best_xi = get_best_xi_score(best_squad)
    
    print(f"Initial Score: {best_xi_score:.2f}")
    
    # Optimization Loop
    iterations = 50000
    print(f"Optimizing for {iterations} iterations...")
    
    for i in range(iterations):
        # Construct neighbor
        new_squad = best_squad[:]
        
        # Swap logic
        idx = random.randint(0, 14)
        p_out = new_squad[idx]
        pos = p_out['position']
        
        if pos == 'GK': pool = gks
        elif pos == 'DEF': pool = defs
        elif pos == 'MID': pool = mids
        else: pool = fwds
        
        p_in = random.choice(pool)
        
        # Don't swap if same player
        if p_in['name'] == p_out['name']: # Using name as ID
            continue
            
        # Check if p_in already in squad
        if any(p['name'] == p_in['name'] for p in new_squad):
            continue
            
        new_squad[idx] = p_in
        
        if is_valid_squad(new_squad):
            score, xi = get_best_xi_score(new_squad)
            if score > best_xi_score:
                best_xi_score = score
                best_squad = new_squad
                best_xi = xi
                # if i % 1000 == 0:
                #     print(f"Iter {i}: New Best Score {best_xi_score:.2f}")

    print("-" * 30)
    print(f"OPTIMAL SQUAD (Predicted GW {max_gw} Score: {best_xi_score:.2f})")
    print("-" * 30)
    
    # Sort XI by position order
    pos_order = {'GK': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
    best_xi.sort(key=lambda x: pos_order[x['position']])
    
    total_cost = sum(p['value'] for p in best_squad)
    print(f"Total Cost: £{total_cost/10:.1f}m")
    print(f"Starting XI:")
    for p in best_xi:
        print(f"{p['position']}: {p['name']} (Pred: {p['Predicted']:.2f}, Cost: £{p['value']/10:.1f}m)")
        
    print("-" * 30)
    print("Bench:")
    bench = [p for p in best_squad if p not in best_xi]
    for p in bench:
        print(f"{p['position']}: {p['name']} (Pred: {p['Predicted']:.2f}, Cost: £{p['value']/10:.1f}m)")

if __name__ == "__main__":
    select_best_team()
