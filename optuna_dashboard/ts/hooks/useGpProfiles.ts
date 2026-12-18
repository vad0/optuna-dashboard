import * as Optuna from "@optuna/types"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { FetchAPIClientError } from "../apiClient"
import { useAPIClient } from "../apiClientProvider"

// While a study gains trials, the server answers with its last fit for some time.
const STALE_FIT_REFETCH_INTERVAL_MS = 30 * 1000

export const useGpProfiles = ({
  studyId,
  numCompletedTrials,
  quantile,
  conditions,
  enabled,
}: {
  studyId: number | undefined
  numCompletedTrials: number
  // The quantile of the expected objective that the optimum is the best point of.
  quantile: number
  // The condition parameters of the page: the optimum and the profiles keep to them.
  conditions: Optuna.ParamCondition[]
  enabled: boolean
}) => {
  const { apiClient } = useAPIClient()
  const { data, isFetching, error } = useQuery<
    Optuna.GpProfiles,
    FetchAPIClientError<{ reason: string }>
  >({
    enabled: enabled && studyId !== undefined,
    queryKey: ["gpProfiles", studyId, numCompletedTrials, quantile, conditions],
    queryFn: () => {
      if (studyId === undefined) {
        return Promise.reject(new Error("Invalid studyId"))
      }
      return apiClient.getGpProfiles(studyId, quantile, conditions)
    },
    // The band of the previous fit, quantile or conditions stays on the plot while the next one
    // is computed.
    placeholderData: keepPreviousData,
    refetchInterval: (query) => {
      const fit = query.state.data
      return fit !== undefined && fit.n_completed_trials < numCompletedTrials
        ? STALE_FIT_REFETCH_INTERVAL_MS
        : false
    },
    staleTime: Infinity,
    gcTime: 30 * 60 * 1000, // 30 minutes
  })

  return {
    gpProfiles: error ? undefined : data,
    isFetching,
    errorReason: error
      ? error.response?.data.reason ?? error.message
      : undefined,
  }
}
