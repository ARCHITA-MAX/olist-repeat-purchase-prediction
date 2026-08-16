"use client";

import { useEffect, useState, useCallback } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, BarChart, Bar, Cell, ReferenceLine,
} from "recharts";
import { TrendingUp, Users, Target, Sparkles } from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8001";

type Summary = {
  total_customers: number;
  class_counts: { no_repeat: number; repeat: number };
  repeat_rate: number;
  roc_auc: number;
  roc_points: { fpr: number; tpr: number }[];
  confusion_matrix: number[][];
  state_rates: { customer_state: string; customers: number; repeat_rate: number }[];
};

type FeatureImportance = { feature: string; importance: number }[];

const STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "ES", "GO"];
const PAYMENT_TYPES = ["credit_card", "boleto", "voucher", "debit_card"];
const CATEGORIES = ["electronics", "bed_bath_table", "furniture_decor", "sports_leisure", "cool_stuff", "computers_accessories", "health_beauty"];

const FEATURE_LABELS: Record<string, string> = {
  total_freight: "Freight cost",
  payment_installments: "Payment installments",
  payment_value: "Payment value",
  total_price: "Order price",
  delivery_delay_vs_estimate: "Delivery delay vs estimate",
  delivery_days: "Delivery days",
  review_score: "Review score",
  item_count: "Item count",
};

export default function Dashboard() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [features, setFeatures] = useState<FeatureImportance>([]);
  const [apiUp, setApiUp] = useState(false);

  const [form, setForm] = useState({
    delivery_days: 10,
    delivery_delay_vs_estimate: -5,
    item_count: 1,
    total_price: 150,
    total_freight: 20,
    payment_installments: 3,
    payment_value: 170,
    review_score: 5,
    customer_state: "SP",
    payment_type: "credit_card",
    product_category_name_english: "electronics",
  });
  const [prediction, setPrediction] = useState<{ repeat_probability: number; prediction: string } | null>(null);
  const [predicting, setPredicting] = useState(false);

  const load = useCallback(async () => {
    try {
      const [sRes, fRes] = await Promise.all([
        fetch(`${API_URL}/api/summary`),
        fetch(`${API_URL}/api/feature-importance`),
      ]);
      setApiUp(sRes.ok);
      if (sRes.ok) setSummary(await sRes.json());
      if (fRes.ok) setFeatures((await fRes.json()).features);
    } catch {
      setApiUp(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  async function runPrediction() {
    setPredicting(true);
    try {
      const res = await fetch(`${API_URL}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      if (res.ok) setPrediction(await res.json());
    } catch {
      // silent -- form stays usable
    } finally {
      setPredicting(false);
    }
  }

  const fmtPct = (n: number) => `${(n * 100).toFixed(1)}%`;

  return (
    <div className="min-h-screen" style={{ background: "var(--bg)" }}>
      <header className="border-b" style={{ borderColor: "var(--border)" }}>
        <div className="max-w-6xl mx-auto px-6 py-5 flex items-center justify-between">
          <div>
            <h1
              className="text-xl italic"
              style={{ fontFamily: "var(--font-display)", fontWeight: 600, color: "var(--text-primary)" }}
            >
              Does a good first order bring customers back?
            </h1>
            <p className="text-sm mt-1" style={{ color: "var(--text-tertiary)" }}>
              Repeat-purchase prediction on the Olist marketplace, 93k real customers
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono" style={{ color: "var(--text-tertiary)" }}>
            <div className="w-2 h-2 rounded-full" style={{ background: apiUp ? "var(--loyal)" : "var(--text-tertiary)" }} />
            {apiUp ? "API connected" : "API offline"}
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-10">
        {summary && (
          <>
            {/* Headline stat */}
            <div
              className="rounded-2xl border p-8 mb-8 flex items-center gap-8"
              style={{ borderColor: "var(--border)", background: "var(--panel)" }}
            >
              <div>
                <div className="text-xs uppercase tracking-widest mb-2" style={{ color: "var(--text-tertiary)" }}>
                  The honest headline
                </div>
                <div
                  className="text-4xl mb-2"
                  style={{ fontFamily: "var(--font-display)", fontWeight: 600, color: "var(--risk)" }}
                >
                  Only {fmtPct(summary.repeat_rate)} of customers return
                </div>
                <p className="text-sm max-w-xl" style={{ color: "var(--text-secondary)" }}>
                  And first-order experience barely predicts who does. This model
                  reaches {summary.roc_auc.toFixed(2)} ROC-AUC — real, but weak
                  (0.5 is random guessing). The finding <em style={{ fontStyle: "italic" }}>is</em> the insight.
                </p>
              </div>
            </div>

            {/* Stat cards */}
            <div className="grid grid-cols-3 gap-4 mb-8">
              <StatCard icon={<Users size={16} style={{ color: "var(--text-secondary)" }} />} value={summary.total_customers.toLocaleString()} label="customers analyzed" />
              <StatCard icon={<Target size={16} style={{ color: "var(--risk)" }} />} value={summary.roc_auc.toFixed(3)} label="ROC-AUC (0.5 = random)" />
              <StatCard icon={<TrendingUp size={16} style={{ color: "var(--loyal)" }} />} value={summary.class_counts.repeat.toLocaleString()} label="repeat customers found" />
            </div>

            <div className="grid grid-cols-2 gap-6 mb-8">
              {/* ROC curve */}
              <ChartPanel title="ROC curve — barely above random">
                <ResponsiveContainer width="100%" height={220}>
                  <LineChart data={summary.roc_points}>
                    <CartesianGrid strokeDasharray="2 4" stroke="var(--border)" />
                    <XAxis dataKey="fpr" tick={{ fontSize: 10, fill: "var(--text-tertiary)" }} tickFormatter={(v) => v.toFixed(1)} />
                    <YAxis tick={{ fontSize: 10, fill: "var(--text-tertiary)" }} tickFormatter={(v) => v.toFixed(1)} />
                    <Tooltip contentStyle={{ background: "var(--panel-raised)", border: "1px solid var(--border-bright)", borderRadius: 8, fontSize: 12 }} />
                    <Line type="monotone" dataKey="tpr" stroke="var(--risk)" strokeWidth={2} dot={false} />
                    <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--text-tertiary)" strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              </ChartPanel>

              {/* Feature importance */}
              <ChartPanel title="What the model actually leans on">
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={features} layout="vertical" margin={{ left: 10 }}>
                    <XAxis type="number" tick={{ fontSize: 10, fill: "var(--text-tertiary)" }} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      tick={{ fontSize: 10, fill: "var(--text-secondary)" }}
                      tickFormatter={(v) => FEATURE_LABELS[v] || v}
                      width={130}
                    />
                    <Tooltip contentStyle={{ background: "var(--panel-raised)", border: "1px solid var(--border-bright)", borderRadius: 8, fontSize: 12 }} />
                    <Bar dataKey="importance" radius={[0, 4, 4, 0]}>
                      {features.map((_, i) => (
                        <Cell key={i} fill={i === 0 ? "var(--risk)" : "var(--border-bright)"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
                <p className="text-xs mt-2" style={{ color: "var(--text-tertiary)" }}>
                  No feature dominates — the strongest signal (freight cost) still
                  only scores 0.12 importance.
                </p>
              </ChartPanel>
            </div>

            {/* Interactive predictor */}
            <div
              className="rounded-2xl border p-6"
              style={{ borderColor: "var(--border)", background: "var(--panel)" }}
            >
              <div className="flex items-center gap-2 mb-1">
                <Sparkles size={16} style={{ color: "var(--neutral)" }} />
                <div className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                  Try it yourself: does a perfect order actually help?
                </div>
              </div>
              <p className="text-xs mb-5" style={{ color: "var(--text-tertiary)" }}>
                Set an extreme &quot;great&quot; order vs an extreme &quot;terrible&quot; one and compare —
                the probability barely moves.
              </p>

              <div className="grid grid-cols-2 gap-x-8 gap-y-4 mb-6">
                <Field label="Delivery days">
                  <input type="range" min={1} max={40} value={form.delivery_days}
                    onChange={(e) => setForm({ ...form, delivery_days: +e.target.value })}
                    className="w-full" />
                  <span className="text-xs font-mono" style={{ color: "var(--text-secondary)" }}>{form.delivery_days} days</span>
                </Field>
                <Field label="Review score">
                  <input type="range" min={1} max={5} value={form.review_score}
                    onChange={(e) => setForm({ ...form, review_score: +e.target.value })}
                    className="w-full" />
                  <span className="text-xs font-mono" style={{ color: "var(--text-secondary)" }}>{form.review_score} / 5</span>
                </Field>
                <Field label="Order price (R$)">
                  <input type="range" min={20} max={1000} step={10} value={form.total_price}
                    onChange={(e) => setForm({ ...form, total_price: +e.target.value, payment_value: +e.target.value + form.total_freight })}
                    className="w-full" />
                  <span className="text-xs font-mono" style={{ color: "var(--text-secondary)" }}>R$ {form.total_price}</span>
                </Field>
                <Field label="Delivery vs estimate (days)">
                  <input type="range" min={-20} max={20} value={form.delivery_delay_vs_estimate}
                    onChange={(e) => setForm({ ...form, delivery_delay_vs_estimate: +e.target.value })}
                    className="w-full" />
                  <span className="text-xs font-mono" style={{ color: "var(--text-secondary)" }}>
                    {form.delivery_delay_vs_estimate > 0 ? `${form.delivery_delay_vs_estimate}d late` : `${-form.delivery_delay_vs_estimate}d early`}
                  </span>
                </Field>
                <Field label="State">
                  <select value={form.customer_state} onChange={(e) => setForm({ ...form, customer_state: e.target.value })}
                    className="w-full text-sm rounded-lg px-3 py-2 border" style={{ background: "var(--panel-raised)", borderColor: "var(--border-bright)", color: "var(--text-primary)" }}>
                    {STATES.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </Field>
                <Field label="Product category">
                  <select value={form.product_category_name_english} onChange={(e) => setForm({ ...form, product_category_name_english: e.target.value })}
                    className="w-full text-sm rounded-lg px-3 py-2 border" style={{ background: "var(--panel-raised)", borderColor: "var(--border-bright)", color: "var(--text-primary)" }}>
                    {CATEGORIES.map((c) => <option key={c} value={c}>{c.replace(/_/g, " ")}</option>)}
                  </select>
                </Field>
              </div>

              <div className="flex items-center gap-4">
                <button
                  onClick={runPrediction}
                  disabled={predicting}
                  className="px-5 py-2.5 rounded-lg text-sm font-medium disabled:opacity-50"
                  style={{ background: "var(--risk)", color: "#1a120c" }}
                >
                  {predicting ? "Predicting..." : "Predict repeat-purchase probability"}
                </button>
                {prediction && (
                  <div className="flex items-center gap-3">
                    <div
                      className="text-2xl"
                      style={{ fontFamily: "var(--font-mono)", color: prediction.prediction === "repeat" ? "var(--loyal)" : "var(--risk)" }}
                    >
                      {fmtPct(prediction.repeat_probability)}
                    </div>
                    <span className="text-xs" style={{ color: "var(--text-tertiary)" }}>
                      predicted probability of a repeat purchase
                    </span>
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {!summary && (
          <div className="text-center py-20 text-sm" style={{ color: "var(--text-tertiary)" }}>
            {apiUp ? "Loading..." : "Waiting for API connection..."}
          </div>
        )}
      </main>
    </div>
  );
}

function StatCard({ icon, value, label }: { icon: React.ReactNode; value: string; label: string }) {
  return (
    <div className="rounded-xl border p-4" style={{ borderColor: "var(--border)", background: "var(--panel)" }}>
      <div className="mb-2">{icon}</div>
      <div className="text-2xl" style={{ fontFamily: "var(--font-mono)", color: "var(--text-primary)" }}>{value}</div>
      <div className="text-xs mt-1" style={{ color: "var(--text-tertiary)" }}>{label}</div>
    </div>
  );
}

function ChartPanel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border p-5" style={{ borderColor: "var(--border)", background: "var(--panel)" }}>
      <div className="text-xs uppercase tracking-wider mb-4" style={{ color: "var(--text-tertiary)" }}>{title}</div>
      {children}
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <div className="text-xs mb-1.5" style={{ color: "var(--text-secondary)" }}>{label}</div>
      {children}
    </label>
  );
}
