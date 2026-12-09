import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { History, ShieldCheck } from 'lucide-react';
import PageLayout from '../components/layout/PageLayout';
import HistoryFilters from '../components/history/HistoryFilters';
import HistoryTable from '../components/history/HistoryTable';
import EmptyState from '../components/common/EmptyState';
import { historyService } from '../services/historyService';
import { analysisService } from '../services/analysisService';
import { authService } from '../services/authService';
import { appConfig } from '../config/appConfig';

export default function HistoryPage() {
  const [records, setRecords] = useState([]);
  const [nextCursor, setNextCursor] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [filterType, setFilterType] = useState('all');
  const [legacyCount] = useState(() => historyService.getLegacyHistory().length);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState('');
  const [deletingId, setDeletingId] = useState(null);
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;

    const loadHistory = async () => {
      setLoading(true);
      setError('');
      setRecords([]);
      setNextCursor(null);

      if (appConfig.isDemoMode) {
        setError('Account history is unavailable in Demo Mode. Switch to live mode and sign in to use server history.');
        setLoading(false);
        return;
      }
      if (!authService.getToken()) {
        setError('Sign in with a valid account token to view your server history.');
        setLoading(false);
        return;
      }

      try {
        const page = await historyService.getHistory({ filter: filterType });
        if (active) {
          setRecords(page.records);
          setNextCursor(page.nextCursor);
        }
      } catch (loadError) {
        if (active) setError(loadError.message || 'Could not load server history.');
      } finally {
        if (active) setLoading(false);
      }
    };

    loadHistory();
    return () => {
      active = false;
    };
  }, [filterType, refreshKey]);

  const visibleRecords = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    if (!query) return records;
    return records.filter((record) => record.filename.toLowerCase().includes(query));
  }, [records, searchQuery]);

  const handleLoadMore = async () => {
    if (!nextCursor || loadingMore) return;
    setLoadingMore(true);
    setError('');
    try {
      const page = await historyService.getHistory({
        cursor: nextCursor,
        filter: filterType,
      });
      setRecords((current) => [...current, ...page.records]);
      setNextCursor(page.nextCursor);
    } catch (loadError) {
      setError(loadError.message || 'Could not load more history.');
    } finally {
      setLoadingMore(false);
    }
  };

  const handleDelete = async (id) => {
    setDeletingId(id);
    setError('');
    try {
      await analysisService.deleteAnalysis(id);
      setRefreshKey((current) => current + 1);
    } catch (deleteError) {
      setError(deleteError.message || 'Could not delete this analysis.');
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <PageLayout>
      <div className="container mx-auto px-4 py-8 max-w-6xl">
        <div className="flex items-center space-x-3 mb-8">
          <div className="p-3 bg-card border border-border rounded-xl text-accent-cyan">
            <History className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-2xl font-bold text-slate-100">Analysis History</h1>
            <p className="text-sm text-slate-400 mt-1">
              Account-scoped analyses stored by the server.
            </p>
          </div>
        </div>

        <div className="mb-6 rounded-lg border border-accent-cyan/20 bg-accent-cyan/5 p-4 text-sm text-slate-300">
          <div className="flex items-start gap-3">
            <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-accent-cyan" />
            <p>
              Browser-only history from earlier versions is read-only and is not imported.
              {legacyCount > 0
                ? ` ${legacyCount} local ${legacyCount === 1 ? 'record remains' : 'records remain'} in this browser; this page will not change or delete them.`
                : ' Any older browser-only records will remain untouched.'}
            </p>
          </div>
        </div>

        <HistoryFilters
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          activeFilter={filterType}
          onFilterChange={setFilterType}
        />

        {error && (
          <div role="alert" className="mt-6 rounded-lg border border-red-500/30 bg-red-950/20 p-4 text-sm text-red-200">
            <p>{error}</p>
            {!appConfig.isDemoMode && (
              <Link
                to="/login"
                state={{ from: { pathname: '/history' } }}
                className="mt-2 inline-block font-semibold underline"
              >
                {authService.getToken() ? 'Sign in again' : 'Sign in'}
              </Link>
            )}
            {authService.getToken() && !appConfig.isDemoMode && (
              <button
                type="button"
                onClick={() => setRefreshKey((current) => current + 1)}
                className="mt-2 block font-semibold underline"
              >
                Retry
              </button>
            )}
          </div>
        )}

        {loading ? (
          <div role="status" className="mt-8 rounded-xl border border-border bg-card p-8 text-center text-sm text-slate-400">
            Loading account history…
          </div>
        ) : visibleRecords.length > 0 ? (
          <>
            <HistoryTable
              records={visibleRecords}
              onDeleteItem={handleDelete}
              deletingId={deletingId}
            />
            {nextCursor && (
              <div className="mt-6 text-center">
                <button
                  type="button"
                  onClick={handleLoadMore}
                  disabled={loadingMore}
                  className="rounded-lg border border-border bg-card px-5 py-2 text-sm text-slate-200 hover:bg-card-subtle disabled:opacity-50"
                >
                  {loadingMore ? 'Loading…' : 'Load more'}
                </button>
              </div>
            )}
          </>
        ) : !error ? (
          <EmptyState
            title={searchQuery ? 'No matching analyses' : 'No history yet'}
            description={
              searchQuery
                ? 'Try another filename or clear the search field.'
                : 'Completed analyses saved to your account will appear here.'
            }
          />
        ) : null}
      </div>
    </PageLayout>
  );
}
