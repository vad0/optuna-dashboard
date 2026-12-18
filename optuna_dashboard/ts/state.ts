import { DarkColorTemplates, LightColorTemplates } from "@optuna/react"
import * as Optuna from "@optuna/types"
import { atom, useAtomValue } from "jotai"
import { usePlotlyPyIsAvailable } from "./hooks/useAPIMeta"
import { useLocalStorage } from "./hooks/useLocalStorage"
import {
  Artifact,
  PlotlyColorTheme,
  StudyDetail,
  StudyDetails,
  StudySummary,
} from "./types/optuna"

export const studySummariesState = atom<StudySummary[]>([])

export const studyDetailsState = atom<StudyDetails>({})

export const trialsUpdatingState = atom<{ [trialId: string]: boolean }>({})

// TODO(c-bata): Consider representing the state as boolean.
export const reloadIntervalState = atom<number>(10)

export const drawerOpenState = atom<boolean>(false)

export const isFileUploading = atom<boolean>(false)

export const studySummariesLoadingState = atom<boolean>(false)

export const studyDetailLoadingState = atom<Record<number, boolean>>({})

export const trialListDurationTimeUnitState = atom<"ms" | "s" | "min" | "h">(
  "ms"
)

// A condition as its form holds it: the bounds of a range are the text of their fields.
export type ParamConditionInput =
  | { kind: "range"; name: string; low: string; high: string }
  | { kind: "choices"; name: string; values: string[] }

// The conditions that narrow the trials of a study's plots, by study id. They are kept while the
// user moves between the pages.
export const paramConditionInputsState = atom<
  Record<number, ParamConditionInput[]>
>({})

export const usePlotBackendRendering = () => {
  return useLocalStorage<boolean>("plotBackendRendering", false)
}

export const useSliceGpBand = () => {
  return useLocalStorage<boolean>("sliceGpBand", false)
}

// The quantile of the expected objective that the slice plot's GP optimum is the best point of.
export const useSliceGpOptimumQuantile = () => {
  return useLocalStorage<number>("sliceGpOptimumQuantile", 0.5)
}

export const usePlotlyColorThemeState = () => {
  return useLocalStorage<PlotlyColorTheme>("plotlyColorTheme", {
    dark: "default",
    light: "default",
  })
}

export const useStudyDetailValue = (studyId: number): StudyDetail | null => {
  const studyDetails = useAtomValue(studyDetailsState)
  return studyDetails[studyId] || null
}

export const useStudySummaryValue = (studyId: number): StudySummary | null => {
  const studySummaries = useAtomValue(studySummariesState)
  return studySummaries.find((s) => s.study_id === studyId) || null
}

export const useTrialUpdatingValue = (trialId: number): boolean => {
  const updating = useAtomValue(trialsUpdatingState)
  return updating[trialId] || false
}

export const useStudyDirections = (
  studyId: number
): Optuna.StudyDirection[] | null => {
  const studyDetail = useStudyDetailValue(studyId)
  const studySummary = useStudySummaryValue(studyId)
  return studyDetail?.directions || studySummary?.directions || null
}

export const useStudyIsPreferential = (studyId: number): boolean | null => {
  const studyDetail = useStudyDetailValue(studyId)
  const studySummary = useStudySummaryValue(studyId)
  return studyDetail?.is_preferential || studySummary?.is_preferential || null
}

export const useStudyName = (studyId: number): string | null => {
  const studyDetail = useStudyDetailValue(studyId)
  const studySummary = useStudySummaryValue(studyId)
  return studyDetail?.name || studySummary?.study_name || null
}

export const useArtifacts = (studyId: number, trialId: number): Artifact[] => {
  const study = useStudyDetailValue(studyId)
  const trial = study?.trials.find((t) => t.trial_id === trialId)
  if (trial === undefined) {
    return []
  }
  return trial.artifacts
}

export const usePlotlyColorTheme = (mode: string): Partial<Plotly.Template> => {
  const [theme] = usePlotlyColorThemeState()
  if (mode === "dark") {
    return DarkColorTemplates[theme.dark]
  } else {
    return LightColorTemplates[theme.light]
  }
}

// TODO(c-bata): Move this function under the hooks/ directory
export const useBackendRender = (): boolean => {
  const [plotBackendRendering] = usePlotBackendRendering()
  const plotlypyIsAvailable = usePlotlyPyIsAvailable()

  if (plotBackendRendering) {
    if (plotlypyIsAvailable) {
      return true
    }
  }
  return false
}
