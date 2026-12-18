import {
  Alert,
  Autocomplete,
  Box,
  Button,
  Card,
  CardContent,
  TextField,
  Typography,
  useTheme,
} from "@mui/material"
import {
  ParamCondition,
  filterTrialsByParamConditions,
  useMergedUnionSearchSpace,
} from "@optuna/react"
import * as Optuna from "@optuna/types"
import { useAtom, useAtomValue } from "jotai"
import { FC, useMemo } from "react"
import {
  ParamConditionInput,
  paramConditionInputsState,
  useBackendRender,
} from "../state"
import { StudyDetail } from "../types/optuna"

// The bound a field holds: null when the field is empty, undefined when its text is not a number.
const parseBound = (text: string): number | null | undefined => {
  const trimmed = text.trim()
  if (trimmed === "") {
    return null
  }
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : undefined
}

// A bound that is not a number is left open.
const toParamConditions = (inputs: ParamConditionInput[]): ParamCondition[] =>
  inputs.map((input) =>
    input.kind === "choices"
      ? input
      : {
          kind: "range",
          name: input.name,
          low: parseBound(input.low) ?? null,
          high: parseBound(input.high) ?? null,
        }
  )

const newInput = (item: Optuna.SearchSpaceItem): ParamConditionInput =>
  item.distribution.type === "CategoricalDistribution"
    ? {
        kind: "choices",
        name: item.name,
        values: item.distribution.choices.map((c) => c.value),
      }
    : { kind: "range", name: item.name, low: "", high: "" }

// The conditions of a study's form.
export const useParamConditions = (
  studyId: number | undefined
): ParamCondition[] => {
  const inputs = useAtomValue(paramConditionInputsState)[studyId ?? -1]
  return useMemo(() => toParamConditions(inputs ?? []), [inputs])
}

// The study with only the trials that satisfy the conditions of its form.
export const useConditionedStudy = (
  study: StudyDetail | null
): StudyDetail | null => {
  const conditions = useParamConditions(study?.id)
  return useMemo(() => {
    if (study === null || conditions.length === 0) {
      return study
    }
    return {
      ...study,
      trials: filterTrialsByParamConditions(study.trials, conditions),
    }
  }, [study, conditions])
}

const BoundField: FC<{
  label: string
  bound: number
  value: string
  onChange: (value: string) => void
}> = ({ label, bound, value, onChange }) => (
  <TextField
    label={label}
    placeholder={String(bound)}
    value={value}
    onChange={(e) => onChange(e.target.value)}
    error={parseBound(value) === undefined}
    size="small"
    sx={{ width: "14em" }}
    slotProps={{ inputLabel: { shrink: true } }}
  />
)

export const ParamConditionsForm: FC<{
  study: StudyDetail
  numKeptTrials: number
}> = ({ study, numKeptTrials }) => {
  const theme = useTheme()
  const backendRender = useBackendRender()
  const searchSpace = useMergedUnionSearchSpace(study.union_search_space)
  const [allInputs, setAllInputs] = useAtom(paramConditionInputsState)
  const inputs = allInputs[study.id] ?? []

  const setInputs = (next: ParamConditionInput[]) => {
    setAllInputs((cur) => ({ ...cur, [study.id]: next }))
  }
  const replaceInput = (next: ParamConditionInput) => {
    setInputs(inputs.map((i) => (i.name === next.name ? next : i)))
  }
  const handleParamsChange = (names: string[]) => {
    const next: ParamConditionInput[] = []
    for (const name of [...names].sort()) {
      const item = searchSpace.find((s) => s.name === name)
      const known = inputs.find((i) => i.name === name)
      if (known !== undefined) {
        next.push(known)
      } else if (item !== undefined) {
        next.push(newInput(item))
      }
    }
    setInputs(next)
  }

  return (
    <Card sx={{ margin: theme.spacing(2) }}>
      <CardContent>
        <Typography
          variant="h6"
          sx={{ fontWeight: theme.typography.fontWeightBold }}
        >
          Condition parameters
        </Typography>
        <Typography
          variant="body2"
          color="text.secondary"
          sx={{ margin: theme.spacing(0.5, 0, 2) }}
        >
          The plots of this page show only the trials whose parameters satisfy
          all the conditions. The GP band of the slice plot stays fitted to all
          the trials, but its optimum and its curves keep to the conditions.
        </Typography>
        <Autocomplete
          multiple
          size="small"
          options={searchSpace.map((s) => s.name)}
          value={inputs.map((i) => i.name)}
          onChange={(_, names) => handleParamsChange(names)}
          renderInput={(params) => (
            <TextField
              {...params}
              label="Parameters"
              placeholder={
                inputs.length === 0 ? "Choose the parameters to restrict" : ""
              }
            />
          )}
        />
        {inputs.map((input) => {
          const item = searchSpace.find((s) => s.name === input.name)
          if (item === undefined) {
            return null
          }
          const distribution = item.distribution
          return (
            <Box
              key={input.name}
              sx={{
                display: "flex",
                alignItems: "center",
                gap: theme.spacing(2),
                marginTop: theme.spacing(2),
              }}
            >
              <Typography sx={{ width: "22em", overflowWrap: "anywhere" }}>
                {input.name}
              </Typography>
              {input.kind === "range" &&
                distribution.type !== "CategoricalDistribution" && (
                  <>
                    <BoundField
                      label="min"
                      bound={distribution.low}
                      value={input.low}
                      onChange={(low) => replaceInput({ ...input, low })}
                    />
                    <BoundField
                      label="max"
                      bound={distribution.high}
                      value={input.high}
                      onChange={(high) => replaceInput({ ...input, high })}
                    />
                  </>
                )}
              {input.kind === "choices" &&
                distribution.type === "CategoricalDistribution" && (
                  <Autocomplete
                    multiple
                    size="small"
                    sx={{ flexGrow: 1 }}
                    options={distribution.choices.map((c) => c.value)}
                    value={input.values}
                    onChange={(_, values) => replaceInput({ ...input, values })}
                    renderInput={(params) => (
                      <TextField {...params} label="values" />
                    )}
                  />
                )}
            </Box>
          )
        })}
        {inputs.length > 0 && (
          <Box
            sx={{
              display: "flex",
              alignItems: "center",
              gap: theme.spacing(2),
              marginTop: theme.spacing(2),
            }}
          >
            <Typography variant="body2">
              {numKeptTrials} of {study.trials.length} trials satisfy the
              conditions.
            </Typography>
            <Button size="small" onClick={() => setInputs([])}>
              Clear conditions
            </Button>
          </Box>
        )}
        {inputs.length > 0 && backendRender && (
          <Alert severity="warning" sx={{ marginTop: theme.spacing(2) }}>
            The conditions do not narrow the plots that Plotly.py renders on the
            server. Turn that rendering off in the settings to apply them.
          </Alert>
        )}
      </CardContent>
    </Card>
  )
}
