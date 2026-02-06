# Critical Fix: Removing Survivorship Bias

## The Issue
The current motif_pattern_recognition.py script contains a logic flaw that creates Survivorship Bias in the explosive_motifs database.

### The Flaw
In the function is_strong_upward_move, the code explicitly filters out any pattern that did not result in a significant gain.

### The Consequence
When the backtester or live trader queries this database:
1. It finds historical matches.
2. Every single match in the database is a Winner because the Losers were deleted.
3. The system calculates a 100% Win Rate.
4. This leads to unrealistic backtest results like 333% CAGR.

## The Fix
Modify motif_pattern_recognition.py to store ALL representative patterns, regardless of outcome.

### Code Changes Required

1. Modify is_strong_upward_move:
   Remove the strict positive gain filter. Instead, allow any outcome.

   if gain > -0.99: 
       sub['future_30d_gain'] = gain
       strong_subs.append(sub)

2. Update CLI Arguments:
   Change the default min_pattern_gains to a negative value.

   parser.add_argument(
       '--min_pattern_gains',
       type=float,
       default=-1.0,
       help='Minimum pattern gains threshold',
   )

### Next Steps
1. Apply these changes to motif_pattern_recognition.py.
2. Re-run the full scan.
