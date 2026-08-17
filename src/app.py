"""Tkinter GUI for the Social Media Moderation Analytics Prototype."""

from __future__ import annotations

import os
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox, ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from analytics import (
    ENGAGEMENT_METRICS,
    engagement_statistics,
    moderation_report_correlation,
    posting_activity_pivot,
    report_patterns_by_topic,
    three_variable_categorical_analysis,
)
from config import BACKUP_FILE
from data_manager import SocialMediaDataManager


class ModerationAnalyticsApp(tk.Tk):
    """Moderation dashboard prototype for social media analytics."""

    def __init__(self):
        super().__init__()
        self.title("Social Media Moderation Analytics Prototype")
        self.geometry("1250x780")

        self.manager = SocialMediaDataManager()
        self.canvas = None
        self.toolbar = None

        self._build_layout()

    def _build_layout(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self, padding=12)
        sidebar.grid(row=0, column=0, sticky="ns")

        main = ttk.Frame(self, padding=12)
        main.grid(row=0, column=1, sticky="nsew")
        main.rowconfigure(1, weight=1)
        main.rowconfigure(2, weight=1)
        main.columnconfigure(0, weight=1)

        ttk.Label(sidebar, text="Workflow", font=("Arial", 14, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Button(sidebar, text="1. Load CSV files", command=self.load_csvs).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="2. Clean + prepare", command=self.clean_prepare).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="3. Save JSON backup", command=self.save_backup).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="4. Restore JSON backup", command=self.restore_backup).pack(fill="x", pady=2)

        ttk.Separator(sidebar).pack(fill="x", pady=10)

        ttk.Label(sidebar, text="Analysis", font=("Arial", 14, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Label(sidebar, text="Engagement metric").pack(anchor="w")

        self.metric = tk.StringVar(value="report_count")
        ttk.Combobox(
            sidebar,
            textvariable=self.metric,
            values=ENGAGEMENT_METRICS,
            state="readonly",
        ).pack(fill="x", pady=3)

        ttk.Button(sidebar, text="Basic statistics", command=self.show_statistics).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Report patterns", command=self.show_report_patterns).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Posting pivot", command=self.show_posting_pivot).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Categorical analysis", command=self.show_categorical_table).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Average reports per topic", command=self.show_avg_reports).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Run Full Analysis", command=self.run_analysis).pack(fill="x", pady=5)

        ttk.Separator(sidebar).pack(fill="x", pady=10)

        ttk.Label(sidebar, text="Visualisations", font=("Arial", 14, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Button(sidebar, text="Correlation plot", command=self.plot_correlation).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Posting heatmap", command=self.plot_heatmap).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Distribution", command=self.plot_metric_distribution).pack(fill="x", pady=2)

        ttk.Separator(sidebar).pack(fill="x", pady=10)

        ttk.Button(sidebar, text="Export Results", command=self.export_results).pack(fill="x", pady=2)
        ttk.Button(sidebar, text="Show audit log", command=self.show_audit_log).pack(fill="x", pady=2)

        self.status = tk.StringVar(value="Ready. Load CSV files, then clean and prepare the dataset.")
        ttk.Label(main, textvariable=self.status, font=("Arial", 11)).grid(row=0, column=0, sticky="ew")

        self.output = tk.Text(main, wrap="none", height=14)
        self.output.grid(row=1, column=0, sticky="nsew", pady=(8, 8))

        self.figure_frame = ttk.Frame(main)
        self.figure_frame.grid(row=2, column=0, sticky="nsew")

    def _require_data(self) -> bool:
        if not self.manager.cleaned:
            messagebox.showwarning("No prepared data", "Load and clean/prepare the dataset first.")
            return False
        return True

    def _write_output(self, text: str) -> None:
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, text)

    def _show_figure(self, fig: Figure) -> None:
        for child in self.figure_frame.winfo_children():
            child.destroy()

        self.canvas = FigureCanvasTkAgg(fig, self.figure_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.figure_frame)
        self.toolbar.update()

    def _ensure_output_dirs(self) -> None:
        os.makedirs("outputs/tables", exist_ok=True)
        os.makedirs("outputs/figures", exist_ok=True)
        os.makedirs("logs", exist_ok=True)

    def load_csvs(self) -> None:
        try:
            self.manager.load_csvs()
            self.status.set("CSV files loaded successfully.")
            self._write_output(
                "Loaded raw tables:\n\n"
                + "\n".join(f"{name}: {table.shape}" for name, table in self.manager.raw.items())
            )
            self.manager.audit.log("load_csvs", "Loaded source CSV files")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    def clean_prepare(self) -> None:
        try:
            self.manager.clean_and_prepare()
            self.status.set("Dataset cleaned and prepared for human moderation analysis.")
            self._write_output(self.manager.summary())
            self.manager.audit.log("clean_prepare", "Cleaned, merged and prepared moderation dataset")
        except Exception as exc:
            messagebox.showerror("Cleaning error", str(exc))

    def save_backup(self) -> None:
        try:
            path = self.manager.save_json_backup()
            self.status.set(f"JSON backup saved: {path}")
            self._write_output(f"Saved translated nested JSON backup to:\n{path}")
            self.manager.audit.log("save_backup", f"Saved JSON backup to {path}")
        except Exception as exc:
            messagebox.showerror("Backup error", str(exc))

    def restore_backup(self) -> None:
        try:
            self.manager.restore_from_json_backup(BACKUP_FILE)
            self.status.set("JSON backup restored.")
            self._write_output(self.manager.summary())
            self.manager.audit.log("restore_backup", "Restored JSON backup")
        except Exception as exc:
            messagebox.showerror("Restore error", str(exc))

    def show_statistics(self) -> None:
        if not self._require_data():
            return

        metric = self.metric.get()
        stats = engagement_statistics(self.manager.post_metrics, metric)

        self.manager.audit.log("basic_statistics", f"Calculated mean, median and mode for {metric}")
        self._write_output(
            "Basic engagement statistics\n\n"
            + "\n".join(f"{key}: {value}" for key, value in stats.items())
        )
        self.status.set(f"Statistics calculated for {metric}.")

    def show_report_patterns(self) -> None:
        if not self._require_data():
            return

        table = report_patterns_by_topic(self.manager.post_metrics)
        self.manager.audit.log("report_patterns", "Aggregated reports by topic and moderation level")
        self._write_output(table.to_string(index=False))
        self.status.set("Report pattern table generated.")

    def show_posting_pivot(self) -> None:
        if not self._require_data():
            return

        pivot = posting_activity_pivot(self.manager.human_posts)
        self.manager.audit.log("posting_pivot", "Generated posting activity pivot by hour and topic")
        self._write_output(pivot.to_string())
        self.status.set("Posting activity pivot generated.")

    def show_categorical_table(self) -> None:
        if not self._require_data():
            return

        table = three_variable_categorical_analysis(self.manager.human_interactions)
        self.manager.audit.log(
            "categorical_analysis",
            "Analysed category, moderation level and interaction type",
        )
        self._write_output(table.to_string())
        self.status.set("Three-variable categorical analysis generated.")

    def show_avg_reports(self) -> None:
        if not self._require_data():
            return

        df = (
            self.manager.post_metrics
            .groupby("topic_name", dropna=False)["report_count"]
            .mean()
            .reset_index()
            .rename(columns={"report_count": "average_report_count"})
            .sort_values("average_report_count", ascending=False)
        )

        self.manager.audit.log("avg_reports_per_topic", "Calculated average reports per topic")
        self._write_output(df.to_string(index=False))
        self.status.set("Average reports per topic generated.")

    def generate_insights(self, stats, patterns, pivot, categorical) -> str:
        df = self.manager.post_metrics

        avg_reports = df["report_count"].mean()
        top_topic = (
            df.groupby("topic_name")["report_count"]
            .mean()
            .sort_values(ascending=False)
            .head(1)
        )

        top_topic_name = top_topic.index[0] if not top_topic.empty else "N/A"
        top_topic_value = top_topic.iloc[0] if not top_topic.empty else 0

        topic_level, corr_count, corr_rate = moderation_report_correlation(df)

        return (
            "INTERPRETIVE INSIGHTS\n"
            "---------------------\n"
            f"- Average report count per post: {avg_reports:.2f}\n"
            f"- Topic with highest average report count: {top_topic_name} ({top_topic_value:.2f})\n"
            f"- Correlation between moderation level and reports per post: {corr_count:.2f}\n"
            f"- Correlation using report rate measure: {corr_rate:.2f}\n"
            "- These results should be interpreted cautiously: reporting frequency may reflect genuine harm, "
            "visibility bias, coordinated reporting, or topic sensitivity rather than objective harmfulness.\n"
        )

    def run_analysis(self) -> None:
        if not self._require_data():
            return

        try:
            self._ensure_output_dirs()

            metric = self.metric.get()

            with ThreadPoolExecutor(max_workers=4) as executor:
                future_stats = executor.submit(engagement_statistics, self.manager.post_metrics, metric)
                future_patterns = executor.submit(report_patterns_by_topic, self.manager.post_metrics)
                future_pivot = executor.submit(posting_activity_pivot, self.manager.human_posts)
                future_categorical = executor.submit(
                    three_variable_categorical_analysis,
                    self.manager.human_interactions,
                )

                stats = future_stats.result()
                patterns = future_patterns.result()
                pivot = future_pivot.result()
                categorical = future_categorical.result()

            pd.DataFrame([stats]).to_csv("outputs/tables/engagement_statistics.csv", index=False)
            patterns.to_csv("outputs/tables/report_patterns_by_topic.csv", index=False)
            pivot.to_csv("outputs/tables/posting_activity_pivot.csv")
            categorical.to_csv("outputs/tables/categorical_analysis_table.csv", index=False)

            insights = self.generate_insights(stats, patterns, pivot, categorical)

            fig = self._build_correlation_figure()
            fig.savefig("outputs/figures/moderation_report_correlation.png", bbox_inches="tight")

            heatmap_fig = self._build_heatmap_figure()
            heatmap_fig.savefig("outputs/figures/posting_activity_by_hour_topic.png", bbox_inches="tight")

            distribution_fig = self._build_distribution_figure(metric)
            distribution_fig.savefig("outputs/figures/report_count_distribution.png", bbox_inches="tight")

            self._show_figure(fig)

            self._write_output(
                "FULL ANALYSIS COMPLETE\n\n"
                f"{insights}\n\n"
                f"Statistics:\n{pd.DataFrame([stats]).to_string(index=False)}\n\n"
                f"Report patterns preview:\n{patterns.head().to_string(index=False)}\n\n"
                f"Posting pivot preview:\n{pivot.head().to_string()}\n\n"
                f"Categorical analysis preview:\n{categorical.head().to_string(index=False)}\n\n"
                "Saved files:\n"
                "- outputs/tables/engagement_statistics.csv\n"
                "- outputs/tables/report_patterns_by_topic.csv\n"
                "- outputs/tables/posting_activity_pivot.csv\n"
                "- outputs/tables/categorical_analysis_table.csv\n"
                "- outputs/figures/moderation_report_correlation.png\n"
                "- outputs/figures/posting_activity_by_hour_topic.png\n"
                "- outputs/figures/report_count_distribution.png"
            )

            self.status.set("Concurrent full analysis completed and exported.")
            self.manager.audit.log("run_analysis", "Executed concurrent analysis and exported tables/figures")
        except Exception as exc:
            messagebox.showerror("Analysis error", str(exc))

    def _build_correlation_figure(self) -> Figure:
        topic_level, corr_count, corr_rate = moderation_report_correlation(self.manager.post_metrics)

        fig = Figure(figsize=(8.5, 5.5), dpi=100)
        ax = fig.add_subplot(111)

        ax.scatter(topic_level["moderation_score"], topic_level["reports_per_post"])

        x = topic_level["moderation_score"].astype(float)
        y = topic_level["reports_per_post"].astype(float)

        if len(x.dropna()) > 1:
            import numpy as np
            m, b = np.polyfit(x, y, 1)
            ax.plot(x, m * x + b)

        for _, row in topic_level.iterrows():
            ax.annotate(
                str(row["topic_name"]),
                (row["moderation_score"], row["reports_per_post"]),
                xytext=(5, 5),
                textcoords="offset points",
            )

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Low", "Medium", "High"])
        ax.set_title(
            f"Moderation Level vs Report Frequency "
            f"(count r={corr_count:.2f}, rate r={corr_rate:.2f})"
        )
        ax.set_xlabel("Moderation level")
        ax.set_ylabel("Reports per post")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def _build_heatmap_figure(self) -> Figure:
        pivot = posting_activity_pivot(self.manager.human_posts)

        fig = Figure(figsize=(9, 5.5), dpi=100)
        ax = fig.add_subplot(111)

        image = ax.imshow(pivot.values, aspect="auto")
        fig.colorbar(image, ax=ax, label="Post count")

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)

        ax.set_title("Posting Activity by Hour and Topic")
        ax.set_xlabel("Topic")
        ax.set_ylabel("Hour of day")
        fig.tight_layout()
        return fig

    def _build_distribution_figure(self, metric: str) -> Figure:
        fig = Figure(figsize=(8.5, 5.5), dpi=100)
        ax = fig.add_subplot(111)

        ax.hist(self.manager.post_metrics[metric].dropna(), bins=25)
        ax.set_title(f"Distribution of {metric.replace('_', ' ').title()}")
        ax.set_xlabel(metric.replace("_", " ").title())
        ax.set_ylabel("Post count")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def plot_correlation(self) -> None:
        if not self._require_data():
            return

        fig = self._build_correlation_figure()
        self.manager.audit.log("plot_correlation", "Displayed moderation/report correlation visualisation")
        self._show_figure(fig)
        self.status.set("Correlation visualisation displayed.")

    def plot_heatmap(self) -> None:
        if not self._require_data():
            return

        fig = self._build_heatmap_figure()
        self.manager.audit.log("plot_heatmap", "Displayed posting activity heatmap")
        self._show_figure(fig)
        self.status.set("Posting heatmap displayed.")

    def plot_metric_distribution(self) -> None:
        if not self._require_data():
            return

        metric = self.metric.get()
        fig = self._build_distribution_figure(metric)

        self.manager.audit.log("plot_metric_distribution", f"Displayed distribution for {metric}")
        self._show_figure(fig)
        self.status.set(f"Distribution displayed for {metric}.")

    def show_audit_log(self) -> None:
        try:
            with open(self.manager.audit.log_file, "r", encoding="utf-8") as file:
                self._write_output(file.read())
            self.status.set("Audit log displayed.")
        except FileNotFoundError:
            self._write_output("No audit log exists yet.")
        except Exception as exc:
            messagebox.showerror("Audit log error", str(exc))

    def export_results(self) -> None:
        if not self._require_data():
            return

        try:
            self._ensure_output_dirs()

            self.manager.post_metrics.to_csv("outputs/tables/post_metrics_export.csv", index=False)
            report_patterns_by_topic(self.manager.post_metrics).to_csv(
                "outputs/tables/report_patterns.csv",
                index=False,
            )
            posting_activity_pivot(self.manager.human_posts).to_csv(
                "outputs/tables/posting_activity_pivot.csv",
            )
            three_variable_categorical_analysis(self.manager.human_interactions).to_csv(
                "outputs/tables/categorical_analysis.csv",
                index=False,
            )

            self.status.set("Results exported to outputs/tables.")
            self._write_output(
                "Export complete:\n"
                "- outputs/tables/post_metrics_export.csv\n"
                "- outputs/tables/report_patterns.csv\n"
                "- outputs/tables/posting_activity_pivot.csv\n"
                "- outputs/tables/categorical_analysis.csv"
            )
            self.manager.audit.log("export_results", "Exported analysis tables")
        except Exception as exc:
            messagebox.showerror("Export error", str(exc))


if __name__ == "__main__":
    app = ModerationAnalyticsApp()
    app.mainloop()