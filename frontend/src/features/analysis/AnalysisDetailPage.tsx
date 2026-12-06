import { Link, useParams } from "react-router";

import { ApiError } from "../../api/client";
import { useAnalysis } from "../../api/queries";
import { PageHeader } from "../../components/ui/PageHeader";
import { EmptyState, ErrorNotice, Spinner } from "../../components/ui/States";
import { AnalysisView } from "./AnalysisView";

export function AnalysisDetailPage() {
  const { id = "" } = useParams();
  const query = useAnalysis(id);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <PageHeader title="Saved analysis">
          The stored measurements and predictions of an earlier analysis.
        </PageHeader>
        <Link to="/history" className="text-sm font-medium text-accent hover:underline">
          ← Back to history
        </Link>
      </div>
      {query.isPending ? <Spinner label="Loading the analysis…" /> : null}
      {query.isError ? (
        // An unknown id is 404; an id that is not a UUID is rejected as 422 VALIDATION_ERROR. Neither exists.
        query.error instanceof ApiError &&
        (query.error.code === "NOT_FOUND" || query.error.code === "VALIDATION_ERROR") ? (
          <EmptyState title="This analysis does not exist">
            It may have been recorded in a different database.
          </EmptyState>
        ) : (
          <ErrorNotice error={query.error} title="The analysis could not be loaded" />
        )
      ) : null}
      {query.isSuccess ? <AnalysisView result={query.data} /> : null}
    </div>
  );
}
