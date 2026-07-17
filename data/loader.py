"""
Tweet dataset loader – reads one or more CSV files and merges them into a
single, consistently-named DataFrame.

Expected CSV columns (names are configurable per dataset):
  - text      : tweet body
  - timestamp : when the tweet was posted
  - location  : (optional) user location
"""

import pandas as pd


class TweetDatasetLoader:
    """
    Load and combine multiple tweet datasets from Kaggle (or any CSV source).

    After calling combine_datasets(), the instance exposes self.combined_data
    which is used by downstream pipeline components.
    """

    def __init__(self):
        self.combined_data = None

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def load_dataset(
        self,
        filepath: str,
        text_col: str = 'text',
        time_col: str = 'created_at',
        location_col: str = None,
        sep: str = ',',
    ) -> pd.DataFrame | None:
        """
        Load a single CSV file.

        Parameters
        ----------
        filepath     : path to the CSV file
        text_col     : column that contains the tweet text
        time_col     : column that contains the timestamp
        location_col : (optional) column that contains user location
        sep          : CSV delimiter (default ',')
        """
        print(f"Loading dataset from {filepath}...")
        try:
            df = pd.read_csv(filepath, sep=sep, low_memory=False, on_bad_lines='skip')

            # Normalise column names
            rename_map = {text_col: 'text', time_col: 'timestamp'}
            if location_col and location_col in df.columns:
                rename_map[location_col] = 'location'
            df = df.rename(columns=rename_map)

            df['timestamp'] = (
                pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
                .dt.tz_localize(None)
            )
            df = df.dropna(subset=['timestamp', 'text'])

            print(f"  Loaded {len(df):,} tweets")
            return df

        except Exception as exc:
            print(f"  Error loading {filepath}: {exc}")
            return None

    def combine_datasets(self, dataset_configs: list[dict]) -> pd.DataFrame:
        """
        Load and merge multiple datasets.

        Parameters
        ----------
        dataset_configs : list of dicts, each containing:
            filepath     – required
            text_col     – default 'text'
            time_col     – default 'created_at'
            location_col – optional

        Example
        -------
        configs = [
            {
                'filepath': 'datasets/financial_tweets.csv',
                'text_col': 'text',
                'time_col': 'created_at',
                'location_col': 'user_location',
            },
            {
                'filepath': 'datasets/stock_tweets.csv',
                'text_col': 'tweet_text',
                'time_col': 'date',
            },
        ]
        combined = loader.combine_datasets(configs)
        """
        frames = []
        for cfg in dataset_configs:
            df = self.load_dataset(
                filepath=cfg['filepath'],
                text_col=cfg.get('text_col', 'text'),
                time_col=cfg.get('time_col', 'created_at'),
                location_col=cfg.get('location_col', None),
                sep=cfg.get('sep', ','),
            )
            if df is not None:
                # If the dataset is already curated financial content, mark all rows
                if cfg.get('all_financial', False):
                    df['is_financial'] = True
                frames.append(df)

        if not frames:
            raise ValueError("No datasets loaded successfully – check your file paths.")

        print("\nCombining datasets...")
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values('timestamp').reset_index(drop=True)

        before = len(combined)
        combined = combined.drop_duplicates(subset=['text', 'timestamp'])
        print(f"  Removed {before - len(combined):,} duplicate tweets")

        # Flag tweets that look financial.
        # Rows already marked True (from all_financial datasets) are preserved.
        financial_pattern = (
            'stock|market|nasdaq|trading|invest|portfolio|equity|'
            'qqq|spy|etf|dividend|options|futures|forex|crypto'
        )
        keyword_match = (
            combined['text']
            .str.lower()
            .str.contains(financial_pattern, regex=True, na=False)
        )
        if 'is_financial' in combined.columns:
            combined['is_financial'] = combined['is_financial'].fillna(False) | keyword_match
        else:
            combined['is_financial'] = keyword_match

        self.combined_data = combined

        print(f"\nFinal combined dataset:")
        print(f"  Total tweets    : {len(combined):,}")
        print(f"  Financial tweets: {combined['is_financial'].sum():,}")
        print(f"  Date range      : {combined['timestamp'].min()} to {combined['timestamp'].max()}")

        return combined

    def filter_by_date_range(
        self, start_date, end_date
    ) -> pd.DataFrame:
        """Return a copy of combined_data within [start_date, end_date]."""
        self._require_data()
        mask = (
            (self.combined_data['timestamp'] >= start_date) &
            (self.combined_data['timestamp'] <= end_date)
        )
        filtered = self.combined_data[mask].copy()
        print(
            f"\nFiltered to {start_date.date()} – {end_date.date()}: "
            f"{len(filtered):,} tweets"
        )
        return filtered

    def get_tweets_for_window(
        self, start_time, end_time, financial_only: bool = True
    ) -> list[str]:
        """Return a list of tweet strings within [start_time, end_time)."""
        self._require_data()
        mask = (
            (self.combined_data['timestamp'] >= start_time) &
            (self.combined_data['timestamp'] < end_time)
        )
        if financial_only:
            mask &= self.combined_data['is_financial']
        return self.combined_data.loc[mask, 'text'].tolist()

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _require_data(self):
        if self.combined_data is None:
            raise ValueError("No data loaded. Call combine_datasets() first.")
