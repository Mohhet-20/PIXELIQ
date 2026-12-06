import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { analyzeBatch, analyzeImage, getAnalysis, getModelCard, listAnalyses } from "./client";
import type { AnalysisResult, BatchResult, HistoryQuery } from "./types";

export const queryKeys = {
  analysis: (id: string) => ["analysis", id] as const,
  history: (query: HistoryQuery) => ["history", query] as const,
  model: ["model"] as const,
};

export function useAnalysis(id: string) {
  return useQuery({
    queryKey: queryKeys.analysis(id),
    queryFn: ({ signal }) => getAnalysis(id, signal),
    staleTime: Infinity, // a stored analysis never changes
  });
}

export function useHistory(query: HistoryQuery) {
  return useQuery({
    queryKey: queryKeys.history(query),
    queryFn: ({ signal }) => listAnalyses(query, signal),
    placeholderData: keepPreviousData,
  });
}

export function useModelCard() {
  return useQuery({
    queryKey: queryKeys.model,
    queryFn: ({ signal }) => getModelCard(signal),
    staleTime: Infinity,
  });
}

export function useAnalyzeImage() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (file: File) => analyzeImage(file),
    onSuccess: (result: AnalysisResult) => {
      client.setQueryData(queryKeys.analysis(result.id), result);
      void client.invalidateQueries({ queryKey: ["history"] });
    },
  });
}

export function useAnalyzeBatch() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (files: File[]) => analyzeBatch(files),
    onSuccess: (batch: BatchResult) => {
      for (const item of batch.items) {
        if (item.result) client.setQueryData(queryKeys.analysis(item.result.id), item.result);
      }
      void client.invalidateQueries({ queryKey: ["history"] });
    },
  });
}
