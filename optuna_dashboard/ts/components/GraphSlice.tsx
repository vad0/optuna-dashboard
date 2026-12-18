import {
  Box,
  CircularProgress,
  FormControl,
  FormHelperText,
  FormLabel,
  MenuItem,
  Select,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
  useTheme,
} from "@mui/material"
import {
  GraphContainer,
  PlotSlice,
  useGraphComponentState,
} from "@optuna/react"
import * as Optuna from "@optuna/types"
import * as plotly from "plotly.js-dist-min"
import { FC, useEffect } from "react"
import { StudyDetail } from "ts/types/optuna"
import { PlotType } from "../apiClient"
import { useGpIsAvailable, useGpQuantileLevels } from "../hooks/useAPIMeta"
import { useDebouncedValue } from "../hooks/useDebouncedValue"
import { useGpProfiles } from "../hooks/useGpProfiles"
import { usePlot } from "../hooks/usePlot"
import {
  useBackendRender,
  usePlotlyColorTheme,
  useSliceGpBand,
  useSliceGpOptimumQuantile,
  useStudyDetailValue,
} from "../state"
import { useParamConditions } from "./ParamConditionsForm"

export const GraphSlice: FC<{
  study: StudyDetail | null
}> = ({ study = null }) => {
  if (useBackendRender()) {
    return <GraphSliceBackend study={study} />
  } else {
    return <GraphSliceFrontend study={study} />
  }
}

const formatNumber = (value: number): string =>
  Number.isInteger(value)
    ? value.toString()
    : Number(value.toPrecision(4)).toString()

const formatParamValue = (value: string): string => {
  const parsed = Number(value)
  return value.trim() === "" || Number.isNaN(parsed)
    ? value
    : formatNumber(parsed)
}

const MEDIAN = 0.5
// The GP waits for the condition parameters to stay the same this long, so that typing a bound
// does not ask for an optimum at every key.
const CONDITIONS_DELAY_MS = 500

const quantileName = (quantile: number): string =>
  quantile === MEDIAN ? "median" : `${Math.round(quantile * 100)}% quantile`

// What the optimum of a quantile is to a study of the direction.
const quantileHint = (
  quantile: number,
  direction: Optuna.StudyDirection
): string => {
  if (quantile === MEDIAN) {
    return "The optimum of the expected objective itself."
  }
  const onTheWorseSide =
    direction === "minimize" ? quantile > MEDIAN : quantile < MEDIAN
  return onTheWorseSide
    ? "A cautious optimum: it keeps to where the GP is sure."
    : "An optimistic optimum: it is drawn to where the GP is unsure."
}

const GraphSliceFrontend: FC<{
  study: StudyDetail | null
}> = ({ study }) => {
  const theme = useTheme()
  const colorTheme = usePlotlyColorTheme(theme.palette.mode)
  const gpIsAvailable = useGpIsAvailable()
  const gpQuantileLevels = useGpQuantileLevels()
  const [gpBand, setGpBand] = useSliceGpBand()
  const [storedGpQuantile, setGpQuantile] = useSliceGpOptimumQuantile()
  // The browser can have kept a level that this server does not offer.
  const gpQuantile = gpQuantileLevels.includes(storedGpQuantile)
    ? storedGpQuantile
    : MEDIAN
  const direction = study?.directions[0] ?? "minimize"
  const conditions = useDebouncedValue(
    useParamConditions(study?.id),
    CONDITIONS_DELAY_MS
  )
  // The GP is fitted to all the trials of the study, whichever of them the caller passes.
  const wholeStudy = useStudyDetailValue(study?.id ?? -1) ?? study
  const numCompletedTrials =
    wholeStudy?.trials.filter((t) => t.state === "Complete").length ?? 0

  const gpIsOffered =
    gpIsAvailable && study !== null && study.directions.length === 1
  const { gpProfiles, isFetching, errorReason } = useGpProfiles({
    studyId: study?.id,
    numCompletedTrials,
    quantile: gpQuantile,
    conditions,
    enabled: gpIsOffered && gpBand,
  })
  const gpProfilesShown = gpIsOffered && gpBand ? gpProfiles : undefined

  const gpControl = gpIsOffered ? (
    <>
      <FormControl component="fieldset">
        <FormLabel component="legend">GP confidence band:</FormLabel>
        <Box component="div" sx={{ display: "flex", alignItems: "center" }}>
          <Switch
            checked={gpBand}
            onChange={() => setGpBand((cur) => !cur)}
            value="enable"
            slotProps={{ input: { "aria-label": "GP confidence band" } }}
          />
          {gpBand && isFetching && <CircularProgress size={16} />}
        </Box>
        {gpBand && errorReason !== undefined && (
          <FormHelperText error>{errorReason}</FormHelperText>
        )}
      </FormControl>
      {gpBand && errorReason === undefined && gpQuantileLevels.length > 1 && (
        <FormControl component="fieldset">
          <FormLabel component="legend">GP optimum of:</FormLabel>
          <Select
            value={gpQuantile}
            onChange={(event) => setGpQuantile(Number(event.target.value))}
            SelectDisplayProps={{ "aria-label": "GP optimum of" }}
          >
            {gpQuantileLevels.map((level) => (
              <MenuItem value={level} key={level}>
                {level === MEDIAN ? "Median" : quantileName(level)}
              </MenuItem>
            ))}
          </Select>
          <FormHelperText>{quantileHint(gpQuantile, direction)}</FormHelperText>
        </FormControl>
      )}
    </>
  ) : null

  return (
    <>
      <PlotSlice
        study={study}
        colorTheme={colorTheme}
        gpProfiles={gpProfilesShown}
        extraControls={gpControl}
      />
      {gpProfilesShown !== undefined && (
        <GpSummary
          gpProfiles={gpProfilesShown}
          numCompletedTrials={numCompletedTrials}
          direction={direction}
        />
      )}
    </>
  )
}

// How the estimate of a branch is made.
const fitText = (branch: Optuna.GpBranch): string => {
  if (
    branch.nu !== null &&
    branch.noise_sd !== null &&
    branch.log_marginal_likelihood !== null
  ) {
    return (
      `Matérn ν=${branch.nu} fitted to ${branch.n_fitted_trials} of ` +
      `${branch.n_completed_trials} completed trials, noise sd ` +
      `${formatNumber(branch.noise_sd)}, log marginal likelihood ` +
      `${branch.log_marginal_likelihood.toFixed(1)}`
    )
  }
  if (branch.n_fitted_trials > 0 && branch.noise_sd !== null) {
    // No parameter of the branch varies, so there is nothing to fit a GP over.
    return (
      `the mean of the values of ${branch.n_fitted_trials} completed ` +
      `trials, which all have the same parameters, noise sd ` +
      `${formatNumber(branch.noise_sd)}`
    )
  }
  return `${branch.n_completed_trials} completed trials, too few for a fit`
}

const capitalized = (text: string): string =>
  text.charAt(0).toUpperCase() + text.slice(1)

// The star of the branch whose optimum is the study's overall optimum.
const OVERALL_MARK = "★"

const branchName = (branch: Optuna.GpBranch): string =>
  branch.overall ? `${OVERALL_MARK} ${branch.label}` : branch.label

const GpSummary: FC<{
  gpProfiles: Optuna.GpProfiles
  numCompletedTrials: number
  direction: Optuna.StudyDirection
}> = ({ gpProfiles, numCompletedTrials, direction }) => {
  const theme = useTheme()
  const optimumQuantile = gpProfiles.optimum_quantile
  const levels = gpProfiles.quantile_levels
  const branches = gpProfiles.branches
  // A study whose trials sample different sets of parameters has a fit for each set.
  const several = branches.length > 1
  // The column of the quantile that the optimum is the best point of stands out.
  const ofOptimum = (level: number) =>
    level === optimumQuantile
      ? { fontWeight: theme.typography.fontWeightBold }
      : undefined
  const newerTrials = numCompletedTrials - gpProfiles.n_completed_trials
  const best = `${
    direction === "minimize" ? "lowest" : "highest"
  } ${quantileName(optimumQuantile)}`
  const conditioned = gpProfiles.conditions.length > 0
  // The best trial of a branch is null when none of its completed trials satisfies the
  // conditions.
  const hasBestTrial = branches.some((b) => b.best_trial !== null)
  const withOptimum = branches.filter((b) => b.optimum !== null)
  const paramNames = [
    ...new Set(
      withOptimum.flatMap((b) => b.optimum?.params.map((p) => p.name) ?? [])
    ),
  ].sort()
  const estimatesOf = (branch: Optuna.GpBranch) => {
    const estimates: { label: string; quantiles: number[] }[] = []
    if (branch.optimum !== null) {
      estimates.push({
        label: "GP optimum",
        quantiles: branch.optimum.quantiles,
      })
    }
    if (branch.best_trial !== null) {
      estimates.push({
        label: `Best trial #${branch.best_trial.number} (value ${formatNumber(
          branch.best_trial.value
        )})`,
        quantiles: branch.best_trial.quantiles,
      })
    }
    return estimates
  }

  return (
    <Box component="div" sx={{ marginTop: theme.spacing(2) }}>
      <Typography variant="body2" color="text.secondary">
        {several
          ? `Gaussian processes: the trials sample ${branches.length} sets of parameters, and each set, a branch of the study, has a fit of its own. The bands are the expected objective without the run-to-run noise, the other parameters of the branch held at its GP optimum. The GP optimum of a branch is its point with the ${best} of the expected objective. ${OVERALL_MARK} marks the overall optimum, the best of them.`
          : `${
              // Without a parameter that varies, there is nothing to fit a GP over.
              branches[0].nu !== null
                ? "Gaussian process"
                : "No Gaussian process"
            }: ${fitText(
              branches[0]
            )}. The bands are the expected objective without the run-to-run noise, the other parameters held at the GP optimum. The GP optimum is the point with the ${best} of the expected objective.`}
        {conditioned &&
          ` ${
            several
              ? "The fits take all the trials, but the GP optima"
              : "The fit takes all the trials, but the GP optimum"
          } and the bands keep to the condition parameters, which ${
            gpProfiles.n_conditioned_trials
          } of the ${gpProfiles.n_completed_trials} completed trials satisfy.`}
        {conditioned &&
          hasBestTrial &&
          (several
            ? " The best trial of a branch below is the best of its own among them."
            : " The best trial below is the best of them.")}
        {newerTrials > 0 &&
          ` The ${newerTrials} newest completed trials are not in the ${
            several ? "fits" : "fit"
          } yet.`}
      </Typography>
      <Box
        component="div"
        sx={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "flex-start",
          gap: theme.spacing(4),
          marginTop: theme.spacing(1),
        }}
      >
        <Table size="small" sx={{ width: "auto" }}>
          <TableHead>
            <TableRow>
              {several && <TableCell>Branch</TableCell>}
              <TableCell>Expected objective</TableCell>
              {levels.map((level) => (
                <TableCell key={level} align="right" sx={ofOptimum(level)}>
                  {Math.round(level * 100)}%
                </TableCell>
              ))}
            </TableRow>
          </TableHead>
          <TableBody>
            {branches.flatMap((branch) => {
              const estimates = estimatesOf(branch)
              const ofBranch = (rows: number) =>
                several && (
                  <TableCell rowSpan={rows} sx={{ maxWidth: "24em" }}>
                    {branchName(branch)}
                    <Typography
                      variant="caption"
                      color="text.secondary"
                      component="div"
                    >
                      {capitalized(fitText(branch))}
                    </Typography>
                  </TableCell>
                )
              if (estimates.length === 0) {
                // Without an optimum, the branch says why.
                return [
                  <TableRow key={branch.label}>
                    {ofBranch(1)}
                    <TableCell colSpan={levels.length + 1}>
                      {branch.note}
                    </TableCell>
                  </TableRow>,
                ]
              }
              return estimates.map((estimate, row) => (
                <TableRow key={`${branch.label} ${estimate.label}`}>
                  {row === 0 && ofBranch(estimates.length)}
                  <TableCell>{estimate.label}</TableCell>
                  {estimate.quantiles.map((q, i) => (
                    <TableCell
                      // biome-ignore lint/suspicious/noArrayIndexKey: <explanation>
                      key={i}
                      align="right"
                      sx={ofOptimum(levels[i])}
                    >
                      {formatNumber(q)}
                    </TableCell>
                  ))}
                </TableRow>
              ))
            })}
          </TableBody>
        </Table>
        <Table size="small" sx={{ width: "auto" }}>
          <TableHead>
            <TableRow>
              <TableCell>Parameter</TableCell>
              {several ? (
                withOptimum.map((branch) => (
                  <TableCell key={branch.label} align="right">
                    {branchName(branch)}
                  </TableCell>
                ))
              ) : (
                <TableCell align="right">GP optimum</TableCell>
              )}
            </TableRow>
          </TableHead>
          <TableBody>
            {paramNames.map((name) => (
              <TableRow key={name}>
                <TableCell>{name}</TableCell>
                {withOptimum.map((branch) => {
                  const param = branch.optimum?.params.find(
                    (p) => p.name === name
                  )
                  return (
                    <TableCell key={branch.label} align="right">
                      {/* A branch does not have the parameters of the others. */}
                      {param === undefined
                        ? "–"
                        : formatParamValue(param.value)}
                    </TableCell>
                  )
                })}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Box>
    </Box>
  )
}

const domId = "graph-slice"

const GraphSliceBackend: FC<{
  study: StudyDetail | null
}> = ({ study = null }) => {
  const { graphComponentState, notifyGraphDidRender } = useGraphComponentState()

  const studyId = study?.id
  const numCompletedTrials =
    study?.trials.filter((t) => t.state === "Complete").length || 0

  const { data, layout, error } = usePlot({
    numCompletedTrials,
    studyId,
    plotType: PlotType.Slice,
  })

  useEffect(() => {
    if (data && layout && graphComponentState !== "componentWillMount") {
      plotly.react(domId, data, layout).then(notifyGraphDidRender)
    }
  }, [data, layout, graphComponentState])
  useEffect(() => {
    if (error) {
      console.error(error)
    }
  }, [error])

  return (
    <GraphContainer
      plotDomId={domId}
      graphComponentState={graphComponentState}
    />
  )
}
