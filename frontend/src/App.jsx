import { useCallback, useEffect, useMemo, useState } from "react";
import axios from "axios";
import {
  ShieldCheck,
  LayoutDashboard,
  ArrowLeftRight,
  AlertTriangle,
  Activity,
  RefreshCw,
  TrendingUp,
  CheckCircle,
  XCircle,
  Search,
  Filter,
  CalendarDays,
  X,
  Eye,
  RotateCcw,
  ShieldAlert,
  ChartNoAxesCombined,
} from "lucide-react";
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer } from "recharts";
import "./theme.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const REFRESH_INTERVAL = 30000;

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "transactions", label: "Transactions", icon: ArrowLeftRight },
  { id: "fraud", label: "Fraud Detection", icon: AlertTriangle },
  { id: "risk", label: "Risk Analytics", icon: Activity },
];

function App() {
  const [activePage, setActivePage] = useState("dashboard");

  const [summary, setSummary] = useState(null);
  const [transactions, setTransactions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);

  // Filters
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");

  // Transaction details and SHAP explanation
  const [selectedTransaction, setSelectedTransaction] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [explanationLoading, setExplanationLoading] = useState(false);
  const [explanationError, setExplanationError] = useState("");

  // Fetch dashboard data
  const fetchDashboardData = useCallback(async (showLoader = true) => {
    try {
      if (showLoader) setLoading(true);

      setError("");

      const [summaryResponse, transactionsResponse] = await Promise.all([
        axios.get(`${API_URL}/dashboard/summary`),
        axios.get(`${API_URL}/dashboard/transactions`),
      ]);

      setSummary(summaryResponse.data);
      setTransactions(transactionsResponse.data);
      setLastUpdated(new Date());
    } catch (err) {
      console.error("Dashboard API error:", err);
      setError(
        "Unable to load dashboard data. Please check your backend connection.",
      );
    } finally {
      if (showLoader) setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchDashboardData();

    const interval = setInterval(() => {
      fetchDashboardData(false);
    }, REFRESH_INTERVAL);

    return () => clearInterval(interval);
  }, [fetchDashboardData]);

  // Fetch transaction explanation
  const fetchTransactionExplanation = async (transaction) => {
    setSelectedTransaction(transaction);
    setExplanation(null);
    setExplanationError("");
    setExplanationLoading(true);

    try {
      const response = await axios.get(
        `${API_URL}/dashboard/transactions/${transaction.transaction_id}/explanation`,
      );

      setExplanation(response.data);
    } catch (err) {
      console.error("Explanation API error:", err);
      setExplanationError("Unable to load transaction explanation.");
    } finally {
      setExplanationLoading(false);
    }
  };

  // Close transaction details
  const closeTransactionDetails = () => {
    setSelectedTransaction(null);
    setExplanation(null);
    setExplanationError("");
  };

  // Search and filter transactions
  const filteredTransactions = useMemo(() => {
    return transactions.filter((transaction) => {
      const searchValue = search.toLowerCase().trim();

      const matchesSearch =
        !searchValue ||
        String(transaction.transaction_id).includes(searchValue) ||
        String(transaction.transaction_reference || "")
          .toLowerCase()
          .includes(searchValue) ||
        String(transaction.payment_method || "")
          .toLowerCase()
          .includes(searchValue) ||
        String(transaction.model_name || "")
          .toLowerCase()
          .includes(searchValue);

      const matchesStatus =
        statusFilter === "ALL" ||
        (statusFilter === "FRAUD" && transaction.prediction === 1) ||
        (statusFilter === "LEGITIMATE" && transaction.prediction === 0);

      const transactionDate = new Date(
        transaction.predicted_at,
      ).toLocaleDateString("en-CA");

      const matchesStartDate = !startDate || transactionDate >= startDate;

      const matchesEndDate = !endDate || transactionDate <= endDate;

      return (
        matchesSearch && matchesStatus && matchesStartDate && matchesEndDate
      );
    });
  }, [transactions, search, statusFilter, startDate, endDate]);

  const fraudTransactions = filteredTransactions.filter(
    (transaction) => transaction.prediction === 1,
  );

  const clearFilters = () => {
    setSearch("");
    setStatusFilter("ALL");
    setStartDate("");
    setEndDate("");
  };

  const chartData = summary
    ? [
        {
          name: "Legitimate",
          value: summary.legitimate_transactions,
        },
        {
          name: "Fraud",
          value: summary.fraud_transactions,
        },
      ]
    : [];

  const stats = summary
    ? [
        {
          title: "Total Transactions",
          value: summary.total_transactions,
          icon: ArrowLeftRight,
          color: "text-blue-600",
          bg: "bg-blue-50",
        },
        {
          title: "Legitimate Transactions",
          value: summary.legitimate_transactions,
          icon: CheckCircle,
          color: "text-emerald-600",
          bg: "bg-emerald-50",
        },
        {
          title: "Fraud Transactions",
          value: summary.fraud_transactions,
          icon: AlertTriangle,
          color: "text-red-600",
          bg: "bg-red-50",
        },
        {
          title: "Fraud Rate",
          value: `${summary.fraud_rate}%`,
          icon: TrendingUp,
          color: "text-orange-600",
          bg: "bg-orange-50",
        },
      ]
    : [];

  const pageTitles = {
    dashboard: "Dashboard Overview",
    transactions: "Transaction History",
    fraud: "Fraud Detection",
    risk: "Risk Analytics",
  };

  // Reusable transaction table
  const TransactionTable = ({ data }) => (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="bg-slate-50 text-xs uppercase text-slate-500">
          <tr>
            <th className="px-5 py-4">Transaction</th>
            <th className="px-5 py-4">Amount</th>
            <th className="px-5 py-4">Status</th>
            <th className="px-5 py-4">Fraud Probability</th>
            <th className="px-5 py-4">Date</th>
            <th className="px-5 py-4">Action</th>
          </tr>
        </thead>

        <tbody className="divide-y divide-slate-100">
          {data.map((transaction) => (
            <tr key={transaction.transaction_id} className="hover:bg-slate-50">
              <td className="whitespace-nowrap px-5 py-4 font-medium">
                #{transaction.transaction_id}
              </td>

              <td className="whitespace-nowrap px-5 py-4">
                {transaction.currency} {Number(transaction.amount).toFixed(2)}
              </td>

              <td className="whitespace-nowrap px-5 py-4">
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium ${
                    transaction.prediction === 1
                      ? "bg-red-50 text-red-700"
                      : "bg-emerald-50 text-emerald-700"
                  }`}
                >
                  {transaction.prediction === 1 ? (
                    <XCircle size={13} />
                  ) : (
                    <CheckCircle size={13} />
                  )}

                  {transaction.status}
                </span>
              </td>

              <td className="whitespace-nowrap px-5 py-4 font-medium">
                {(transaction.fraud_probability * 100).toFixed(2)}%
              </td>

              <td className="whitespace-nowrap px-5 py-4 text-slate-500">
                {new Date(transaction.predicted_at).toLocaleString()}
              </td>

              <td className="whitespace-nowrap px-5 py-4">
                <button
                  onClick={() => fetchTransactionExplanation(transaction)}
                  className="flex items-center gap-1 rounded-lg bg-blue-50 px-3 py-2 text-xs font-medium text-blue-700 hover:bg-blue-100"
                >
                  <Eye size={14} />
                  View
                </button>
              </td>
            </tr>
          ))}

          {data.length === 0 && (
            <tr>
              <td colSpan="6" className="px-5 py-10 text-center text-slate-500">
                No transactions found.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800 md:flex">
      {/* SIDEBAR */}
      <aside className="w-full shrink-0 bg-slate-950 text-white md:min-h-screen md:w-64">
        <div className="flex items-center gap-3 border-b border-slate-800 px-6 py-6">
          <div className="rounded-xl bg-blue-600 p-2">
            <ShieldCheck size={25} />
          </div>

          <div>
            <h1 className="text-lg font-bold">FinSight AI</h1>
            <p className="text-xs text-slate-400">Fraud Intelligence</p>
          </div>
        </div>

        {/* NAVIGATION */}
        <nav className="space-y-2 p-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;

            return (
              <button
                key={item.id}
                onClick={() => {
                  setActivePage(item.id);
                  clearFilters();
                }}
                className={`flex w-full items-center gap-3 rounded-lg px-4 py-3 text-sm font-medium transition ${
                  isActive
                    ? "bg-blue-600 text-white"
                    : "text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon size={19} />
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* MODEL STATUS */}
        <div className="mx-4 mt-4 rounded-xl border border-slate-800 p-4">
          <p className="text-xs text-slate-400">AI MODEL</p>
          <p className="mt-2 font-semibold">Random Forest</p>

          <div className="mt-2 flex items-center gap-2 text-xs text-emerald-400">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            Model active
          </div>
        </div>

        {/* AUTO REFRESH */}
        <div className="mx-4 mt-4 rounded-xl border border-slate-800 p-4">
          <p className="text-xs text-slate-400">AUTO REFRESH</p>
          <p className="mt-2 text-sm font-semibold">Every 30 seconds</p>
          <p className="mt-1 text-xs text-slate-500">
            Dashboard data updates automatically.
          </p>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="min-w-0 flex-1 p-5 md:p-8">
        {/* HEADER */}
        <header className="mb-8 flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-sm text-slate-500">Fraud Monitoring</p>

            <h2 className="mt-1 text-2xl font-bold text-slate-900">
              {pageTitles[activePage]}
            </h2>

            <p className="mt-1 text-sm text-slate-500">
              Monitor transactions and detect suspicious activity.
            </p>

            {lastUpdated && (
              <p className="mt-2 text-xs text-slate-400">
                Last updated: {lastUpdated.toLocaleTimeString()}
              </p>
            )}
          </div>

          <button
            onClick={() => fetchDashboardData()}
            disabled={loading}
            className="flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium shadow-sm hover:bg-slate-100 disabled:opacity-50"
          >
            <RefreshCw size={16} />
            Refresh
          </button>
        </header>

        {/* ERROR */}
        {error && (
          <div className="mb-6 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        {/* LOADING */}
        {loading && !summary ? (
          <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-slate-500">
            Loading dashboard data...
          </div>
        ) : summary ? (
          <>
            {/* DASHBOARD PAGE */}
            {activePage === "dashboard" && (
              <>
                <section className="grid gap-5 sm:grid-cols-2 xl:grid-cols-4">
                  {stats.map((stat) => {
                    const Icon = stat.icon;

                    return (
                      <div
                        key={stat.title}
                        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
                      >
                        <div className="flex items-center justify-between">
                          <p className="text-sm text-slate-500">{stat.title}</p>

                          <div className={`rounded-lg p-2 ${stat.bg}`}>
                            <Icon size={20} className={stat.color} />
                          </div>
                        </div>

                        <h3 className="mt-4 text-3xl font-bold text-slate-900">
                          {stat.value}
                        </h3>
                      </div>
                    );
                  })}
                </section>

                <section className="mt-7 grid gap-6 lg:grid-cols-2">
                  <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="font-semibold text-slate-900">
                      Transaction Distribution
                    </h3>

                    <p className="mt-1 text-sm text-slate-500">
                      Legitimate vs fraudulent transactions
                    </p>

                    <div className="mt-4 h-64">
                      {summary.total_transactions > 0 ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <PieChart>
                            <Pie
                              data={chartData}
                              dataKey="value"
                              nameKey="name"
                              cx="50%"
                              cy="50%"
                              outerRadius={90}
                              innerRadius={55}
                              paddingAngle={4}
                            >
                              <Cell fill="#10b981" />
                              <Cell fill="#ef4444" />
                            </Pie>
                            <Tooltip />
                          </PieChart>
                        </ResponsiveContainer>
                      ) : (
                        <div className="flex h-full items-center justify-center text-sm text-slate-400">
                          No transaction data available
                        </div>
                      )}
                    </div>

                    <div className="flex justify-center gap-6 text-sm">
                      <span className="flex items-center gap-2">
                        <span className="h-3 w-3 rounded-full bg-emerald-500" />
                        Legitimate
                      </span>

                      <span className="flex items-center gap-2">
                        <span className="h-3 w-3 rounded-full bg-red-500" />
                        Fraud
                      </span>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="font-semibold text-slate-900">
                      Risk Intelligence
                    </h3>

                    <p className="mt-1 text-sm text-slate-500">
                      Current fraud monitoring overview
                    </p>

                    <div className="mt-6 space-y-5">
                      <div>
                        <div className="mb-2 flex justify-between text-sm">
                          <span className="text-slate-600">Fraud rate</span>
                          <span className="font-semibold text-red-600">
                            {summary.fraud_rate}%
                          </span>
                        </div>

                        <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                          <div
                            className="h-full rounded-full bg-red-500"
                            style={{
                              width: `${Math.min(Number(summary.fraud_rate) || 0, 100)}%`,
                            }}
                          />
                        </div>
                      </div>

                      <div className="rounded-lg bg-red-50 p-4">
                        <div className="flex items-center gap-2 text-red-700">
                          <AlertTriangle size={20} />
                          <span className="font-semibold">Fraud detected</span>
                        </div>

                        <p className="mt-2 text-sm text-red-600">
                          {summary.fraud_transactions} fraudulent transaction(s)
                          detected in the database.
                        </p>
                      </div>

                      <div className="rounded-lg bg-emerald-50 p-4">
                        <div className="flex items-center gap-2 text-emerald-700">
                          <ShieldCheck size={20} />
                          <span className="font-semibold">
                            Model information
                          </span>
                        </div>

                        <p className="mt-2 text-sm text-emerald-700">
                          Random Forest is currently used for transaction
                          classification.
                        </p>
                      </div>
                    </div>
                  </div>
                </section>

                <section className="mt-7 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
                  <div className="flex items-center justify-between border-b border-slate-100 p-5">
                    <div>
                      <h3 className="font-semibold text-slate-900">
                        Recent Transactions
                      </h3>
                      <p className="mt-1 text-sm text-slate-500">
                        Latest transaction predictions
                      </p>
                    </div>

                    <button
                      onClick={() => setActivePage("transactions")}
                      className="text-sm font-medium text-blue-600 hover:text-blue-800"
                    >
                      View all
                    </button>
                  </div>

                  <TransactionTable data={transactions.slice(0, 5)} />
                </section>
              </>
            )}

            {/* TRANSACTIONS PAGE */}
            {activePage === "transactions" && (
              <>
                <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="mb-5 flex items-center gap-2">
                    <Filter size={19} className="text-slate-600" />
                    <h3 className="font-semibold text-slate-900">
                      Search and Filter Transactions
                    </h3>
                  </div>

                  <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
                    <div>
                      <label className="mb-2 block text-xs font-medium text-slate-600">
                        Search transaction
                      </label>

                      <div className="flex items-center rounded-lg border border-slate-200 px-3">
                        <Search size={17} className="text-slate-400" />
                        <input
                          type="text"
                          placeholder="ID, reference, payment method..."
                          value={search}
                          onChange={(e) => setSearch(e.target.value)}
                          className="w-full bg-transparent px-3 py-2.5 text-sm outline-none"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-2 block text-xs font-medium text-slate-600">
                        Transaction status
                      </label>

                      <select
                        value={statusFilter}
                        onChange={(e) => setStatusFilter(e.target.value)}
                        className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-sm outline-none"
                      >
                        <option value="ALL">All transactions</option>
                        <option value="FRAUD">Fraud only</option>
                        <option value="LEGITIMATE">Legitimate only</option>
                      </select>
                    </div>

                    <div>
                      <label className="mb-2 block text-xs font-medium text-slate-600">
                        From date
                      </label>

                      <div className="flex items-center rounded-lg border border-slate-200 px-3">
                        <CalendarDays size={17} className="text-slate-400" />
                        <input
                          type="date"
                          value={startDate}
                          onChange={(e) => setStartDate(e.target.value)}
                          className="w-full px-2 py-2.5 text-sm outline-none"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-2 block text-xs font-medium text-slate-600">
                        To date
                      </label>

                      <div className="flex items-center rounded-lg border border-slate-200 px-3">
                        <CalendarDays size={17} className="text-slate-400" />
                        <input
                          type="date"
                          value={endDate}
                          onChange={(e) => setEndDate(e.target.value)}
                          min={startDate || undefined}
                          className="w-full px-2 py-2.5 text-sm outline-none"
                        />
                      </div>
                    </div>
                  </div>

                  <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
                    <p className="text-sm text-slate-500">
                      Showing{" "}
                      <span className="font-semibold text-slate-800">
                        {filteredTransactions.length}
                      </span>{" "}
                      of {transactions.length} transactions
                    </p>

                    <button
                      onClick={clearFilters}
                      className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50"
                    >
                      <RotateCcw size={15} />
                      Clear filters
                    </button>
                  </div>
                </section>

                <section className="mt-7 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
                  <div className="flex items-center justify-between border-b border-slate-100 p-5">
                    <div>
                      <h3 className="font-semibold text-slate-900">
                        All Transactions
                      </h3>
                      <p className="mt-1 text-sm text-slate-500">
                        Transaction history and model predictions
                      </p>
                    </div>

                    <span className="rounded-lg bg-slate-100 px-3 py-2 text-xs font-medium text-slate-600">
                      {filteredTransactions.length} records
                    </span>
                  </div>

                  <TransactionTable data={filteredTransactions} />
                </section>
              </>
            )}

            {/* FRAUD DETECTION PAGE */}
            {activePage === "fraud" && (
              <>
                <section className="grid gap-5 sm:grid-cols-2 xl:grid-cols-3">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-red-600">
                      <ShieldAlert size={21} />
                      <p className="text-sm font-medium">Fraud detected</p>
                    </div>
                    <h3 className="mt-4 text-3xl font-bold text-slate-900">
                      {summary.fraud_transactions}
                    </h3>
                    <p className="mt-2 text-xs text-slate-500">
                      Fraudulent transactions in database
                    </p>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-orange-600">
                      <TrendingUp size={21} />
                      <p className="text-sm font-medium">Fraud rate</p>
                    </div>
                    <h3 className="mt-4 text-3xl font-bold text-slate-900">
                      {summary.fraud_rate}%
                    </h3>
                    <p className="mt-2 text-xs text-slate-500">
                      Percentage of detected fraud
                    </p>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-blue-600">
                      <Activity size={21} />
                      <p className="text-sm font-medium">Model</p>
                    </div>
                    <h3 className="mt-4 text-xl font-bold text-slate-900">
                      Random Forest
                    </h3>
                    <p className="mt-2 text-xs text-slate-500">
                      Active fraud classification model
                    </p>
                  </div>
                </section>

                <section className="mt-7 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
                  <div className="border-b border-slate-100 p-5">
                    <h3 className="font-semibold text-slate-900">
                      Detected Fraud Transactions
                    </h3>
                    <p className="mt-1 text-sm text-slate-500">
                      Transactions classified as fraudulent by the model
                    </p>
                  </div>

                  <TransactionTable
                    data={transactions.filter(
                      (transaction) => transaction.prediction === 1,
                    )}
                  />
                </section>
              </>
            )}

            {/* RISK ANALYTICS PAGE */}
            {activePage === "risk" && (
              <>
                <section className="grid gap-5 sm:grid-cols-2 xl:grid-cols-3">
                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-orange-600">
                      <ChartNoAxesCombined size={21} />
                      <p className="text-sm font-medium">Overall fraud rate</p>
                    </div>
                    <h3 className="mt-4 text-3xl font-bold text-slate-900">
                      {summary.fraud_rate}%
                    </h3>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-red-600">
                      <AlertTriangle size={21} />
                      <p className="text-sm font-medium">Fraud transactions</p>
                    </div>
                    <h3 className="mt-4 text-3xl font-bold text-slate-900">
                      {summary.fraud_transactions}
                    </h3>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="flex items-center gap-2 text-emerald-600">
                      <CheckCircle size={21} />
                      <p className="text-sm font-medium">
                        Legitimate transactions
                      </p>
                    </div>
                    <h3 className="mt-4 text-3xl font-bold text-slate-900">
                      {summary.legitimate_transactions}
                    </h3>
                  </div>
                </section>

                <section className="mt-7 grid gap-6 lg:grid-cols-2">
                  <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="font-semibold text-slate-900">
                      Risk Distribution
                    </h3>
                    <p className="mt-1 text-sm text-slate-500">
                      Legitimate vs fraudulent transactions
                    </p>

                    <div className="mt-4 h-72">
                      {summary.total_transactions > 0 ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <PieChart>
                            <Pie
                              data={chartData}
                              dataKey="value"
                              nameKey="name"
                              cx="50%"
                              cy="50%"
                              outerRadius={100}
                              innerRadius={60}
                              paddingAngle={4}
                            >
                              <Cell fill="#10b981" />
                              <Cell fill="#ef4444" />
                            </Pie>
                            <Tooltip />
                          </PieChart>
                        </ResponsiveContainer>
                      ) : (
                        <div className="flex h-full items-center justify-center text-sm text-slate-400">
                          No transaction data available
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
                    <h3 className="font-semibold text-slate-900">
                      Fraud Risk Overview
                    </h3>

                    <div className="mt-6 space-y-6">
                      <div>
                        <div className="mb-2 flex justify-between text-sm">
                          <span className="text-slate-600">
                            Fraud percentage
                          </span>
                          <span className="font-semibold text-red-600">
                            {summary.fraud_rate}%
                          </span>
                        </div>

                        <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                          <div
                            className="h-full rounded-full bg-red-500"
                            style={{
                              width: `${Math.min(Number(summary.fraud_rate) || 0, 100)}%`,
                            }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="mb-2 flex justify-between text-sm">
                          <span className="text-slate-600">
                            Legitimate percentage
                          </span>
                          <span className="font-semibold text-emerald-600">
                            {(100 - (Number(summary.fraud_rate) || 0)).toFixed(
                              2,
                            )}
                            %
                          </span>
                        </div>

                        <div className="h-3 overflow-hidden rounded-full bg-slate-100">
                          <div
                            className="h-full rounded-full bg-emerald-500"
                            style={{
                              width: `${Math.max(0, 100 - (Number(summary.fraud_rate) || 0))}%`,
                            }}
                          />
                        </div>
                      </div>

                      <div className="rounded-lg bg-blue-50 p-4">
                        <div className="flex items-center gap-2 text-blue-700">
                          <ShieldCheck size={20} />
                          <span className="font-semibold">AI Model</span>
                        </div>
                        <p className="mt-2 text-sm text-blue-700">
                          Random Forest classification model is used for fraud
                          prediction.
                        </p>
                      </div>
                    </div>
                  </div>
                </section>

                <section className="mt-7 overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
                  <div className="border-b border-slate-100 p-5">
                    <h3 className="font-semibold text-slate-900">
                      High-Risk Transactions
                    </h3>
                    <p className="mt-1 text-sm text-slate-500">
                      Fraud-classified transactions and their probabilities
                    </p>
                  </div>

                  <TransactionTable
                    data={transactions
                      .filter((transaction) => transaction.prediction === 1)
                      .sort(
                        (a, b) => b.fraud_probability - a.fraud_probability,
                      )}
                  />
                </section>
              </>
            )}
          </>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-slate-500">
            No dashboard data available.
          </div>
        )}
      </main>

      {/* TRANSACTION DETAILS MODAL */}
      {selectedTransaction && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4"
          onClick={closeTransactionDetails}
        >
          <div
            className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-2xl bg-white shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-100 p-5">
              <div>
                <h3 className="text-lg font-bold text-slate-900">
                  Transaction Details
                </h3>
                <p className="mt-1 text-sm text-slate-500">
                  Transaction #{selectedTransaction.transaction_id}
                </p>
              </div>

              <button
                onClick={closeTransactionDetails}
                className="rounded-lg p-2 text-slate-500 hover:bg-slate-100"
                aria-label="Close transaction details"
              >
                <X size={20} />
              </button>
            </div>

            <div className="space-y-4 p-5">
              <div
                className={`rounded-xl p-4 ${
                  selectedTransaction.prediction === 1
                    ? "bg-red-50"
                    : "bg-emerald-50"
                }`}
              >
                <p className="text-xs font-medium text-slate-500">
                  PREDICTION RESULT
                </p>

                <div className="mt-2 flex items-center justify-between">
                  <span
                    className={`text-xl font-bold ${
                      selectedTransaction.prediction === 1
                        ? "text-red-700"
                        : "text-emerald-700"
                    }`}
                  >
                    {selectedTransaction.status}
                  </span>

                  {selectedTransaction.prediction === 1 ? (
                    <AlertTriangle size={25} className="text-red-600" />
                  ) : (
                    <ShieldCheck size={25} className="text-emerald-600" />
                  )}
                </div>
              </div>

              {[
                [
                  "Transaction Reference",
                  selectedTransaction.transaction_reference,
                ],
                [
                  "Transaction Amount",
                  `${selectedTransaction.currency} ${Number(selectedTransaction.amount).toFixed(2)}`,
                ],
                ["Payment Method", selectedTransaction.payment_method],
                [
                  "Fraud Probability",
                  `${(selectedTransaction.fraud_probability * 100).toFixed(2)}%`,
                ],
                ["Prediction Value", selectedTransaction.prediction],
                ["AI Model", selectedTransaction.model_name],
                [
                  "Prediction Date",
                  new Date(selectedTransaction.predicted_at).toLocaleString(),
                ],
              ].map(([label, value]) => (
                <div
                  key={label}
                  className="flex flex-col justify-between gap-1 border-b border-slate-100 pb-3 sm:flex-row"
                >
                  <span className="text-sm text-slate-500">{label}</span>

                  <span className="break-all text-sm font-medium text-slate-800 sm:max-w-[65%] sm:text-right">
                    {value ?? "N/A"}
                  </span>
                </div>
              ))}

              {/* SHAP EXPLANATION */}
              <div className="mt-6 border-t border-slate-100 pt-5">
                <h4 className="text-base font-bold text-slate-900">
                  AI Risk Explanation
                </h4>

                <p className="mt-1 text-sm text-slate-500">
                  Understand why the Random Forest model classified this
                  transaction.
                </p>

                {explanationLoading && (
                  <p className="mt-5 text-sm text-slate-500">
                    Calculating SHAP feature contributions...
                  </p>
                )}

                {explanationError && (
                  <p className="mt-5 rounded-lg bg-red-50 p-3 text-sm text-red-700">
                    {explanationError}
                  </p>
                )}

                {explanation && (
                  <div className="mt-5 space-y-5">
                    <div className="grid grid-cols-2 gap-3">
                      <div className="rounded-lg bg-blue-50 p-3">
                        <p className="text-xs text-blue-600">Risk Score</p>
                        <p className="mt-1 text-2xl font-bold text-blue-800">
                          {explanation.risk_score}/100
                        </p>
                      </div>

                      <div className="rounded-lg bg-orange-50 p-3">
                        <p className="text-xs text-orange-600">Risk Category</p>
                        <p className="mt-1 text-2xl font-bold text-orange-800">
                          {explanation.risk_category}
                        </p>
                      </div>
                    </div>

                    <div>
                      <h5 className="font-semibold text-slate-800">
                        Top 5 SHAP Contributing Features
                      </h5>

                      <p className="mt-1 text-xs text-slate-500">
                        Positive values push the prediction towards fraud;
                        negative values push it away from fraud.
                      </p>

                      <div className="mt-4 space-y-4">
                        {(explanation.top_risk_factors || []).map((factor) => {
                          const positive = factor.contribution >= 0;

                          const barWidth = Math.min(
                            (Math.abs(factor.contribution) * 100) / 0.4,
                            100,
                          );

                          return (
                            <div key={factor.feature}>
                              <div className="mb-2 flex justify-between gap-3 text-sm">
                                <span className="font-semibold text-slate-700">
                                  {factor.feature}
                                </span>

                                <span
                                  className={
                                    positive
                                      ? "font-medium text-red-600"
                                      : "font-medium text-emerald-600"
                                  }
                                >
                                  {factor.contribution.toFixed(5)}
                                </span>
                              </div>

                              <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                                <div
                                  className={`h-full rounded-full ${
                                    positive ? "bg-red-500" : "bg-emerald-500"
                                  }`}
                                  style={{
                                    width: `${barWidth}%`,
                                  }}
                                />
                              </div>

                              <p className="mt-1 text-xs text-slate-500">
                                Feature value: {factor.feature_value.toFixed(5)}
                                {" · "}
                                {positive
                                  ? "Increases fraud output"
                                  : "Decreases fraud output"}
                              </p>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="border-t border-slate-100 p-5">
              <button
                onClick={closeTransactionDetails}
                className="w-full rounded-lg bg-slate-900 px-4 py-3 text-sm font-medium text-white hover:bg-slate-800"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
