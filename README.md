# Social Media Moderation Analytics Prototype

Python prototype for COM00142M Advanced Programming summative assessment.

## Quick start in VS Code

1. Open this folder in VS Code.
2. Create/select an Anaconda environment using Python 3.7–3.12.
3. Install libraries if needed:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy the four original CSV files into `data/raw/`:
   - USERS.csv
   - POSTS.csv
   - INTERACTIONS.csv
   - TOPICS.csv
5. Run the GUI:
   ```bash
   python src/app.py
   ```
6. Optional: generate report figures without the GUI:
   ```bash
   python src/generate_report_assets.py
   ```

## What the prototype does

- Loads four CSV files.
- Renames `text_preview` to `content_preview`.
- Cleans missing/inconsistent values.
- Excludes bot accounts from human behaviour analysis.
- Saves/restores translated data as JSON.
- Merges users, posts, interactions and topics for moderation analytics.
- Generates statistics, pivot outputs and visualisations.
- Records audit logs for actions and analysis decisions.
