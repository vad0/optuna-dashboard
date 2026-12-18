import {
  FormControl,
  FormLabel,
  Grid,
  MenuItem,
  Select,
  SelectChangeEvent,
  Switch,
  Typography,
  useTheme,
} from "@mui/material"
import * as Optuna from "@optuna/types"
import * as plotly from "plotly.js-dist-min"
import { FC, ReactNode, useEffect, useState } from "react"
import { useGraphComponentState } from "../hooks/useGraphComponentState"
import { useMergedUnionSearchSpace } from "../utils/searchSpace"
import {
  Target,
  useFilteredTrials,
  useObjectiveAndUserAttrTargets,
  useParamTargets,
} from "../utils/trialFilter"
import { GraphContainer } from "./GraphContainer"
import { DarkColorTemplates } from "./PlotlyColorTemplates"

const isLogScale = (s: Optuna.SearchSpaceItem): boolean => {
  if (s.distribution.type === "CategoricalDistribution") {
    return false
  }
  return s.distribution.log
}

const domId = "plot-slice"

// The colour of a branch's band, by the branch's place in the server's list. The first is the blue
// that a study with one branch has. The order keeps neighbours apart for colour vision
// deficiencies too, on the light surface and on the dark one.
const GP_BRANCH_RGB = [
  "31, 119, 180",
  "244, 114, 48",
  "0, 184, 148",
  "242, 166, 0",
  "238, 127, 172",
  "0, 138, 23",
  "106, 76, 226",
  "236, 70, 71",
]
const GP_BRANCH_RGB_DARK = [
  "31, 119, 180",
  "231, 102, 36",
  "0, 168, 136",
  "210, 142, 5",
  "226, 77, 139",
  "10, 172, 35",
  "152, 135, 239",
  "235, 98, 99",
]
// The branches beyond the palette share a grey.
const GP_BRANCH_RGB_REST = "128, 128, 128"
// The trials of a branch have a marker of their own: the colour alone does not tell them apart.
const GP_BRANCH_SYMBOLS = [
  "circle",
  "square",
  "diamond",
  "triangle-up",
  "triangle-down",
  "cross",
  "x",
  "pentagon",
]
// The share of a category's place on the axis that the boxes of the branches take together.
const GP_BOXES_WIDTH = 0.8
const GP_OUTER_OPACITY = 0.15
const GP_INNER_OPACITY = 0.35
const GP_OPTIMUM_COLOR = "rgb(128, 128, 128)"
// The mark of the optimum is outlined in the colour of the plot's surface, which sets it off from
// the trials and the band under it.
const GP_SURFACE = "rgb(255, 255, 255)"
const GP_SURFACE_DARK = "rgb(17, 17, 17)"
// The first trials are faint and the last ones are strong, in grey so that the GP keeps the blue.
const GP_TRIAL_COLORSCALE: plotly.ColorScale = [
  [0, "rgb(215, 215, 215)"],
  [1, "rgb(40, 40, 40)"],
]
const GP_TRIAL_COLORSCALE_DARK: plotly.ColorScale = [
  [0, "rgb(90, 90, 90)"],
  [1, "rgb(235, 235, 235)"],
]

export const PlotSlice: FC<{
  study: Optuna.Study | null
  colorTheme?: Partial<Plotly.Template>
  // The expected objective of a Gaussian process fitted to the study, drawn over the trials.
  gpProfiles?: Optuna.GpProfiles
  // Controls of the caller, placed below the plot's own.
  extraControls?: ReactNode
}> = ({ study = null, colorTheme, gpProfiles, extraControls }) => {
  const { graphComponentState, notifyGraphDidRender } = useGraphComponentState()

  const theme = useTheme()
  const colorThemeUsed =
    colorTheme ??
    (theme.palette.mode === "dark" ? DarkColorTemplates.default : {})

  const [objectiveTargets, selectedObjective, setObjectiveTarget] =
    useObjectiveAndUserAttrTargets(study)
  const searchSpace = useMergedUnionSearchSpace(study?.union_search_space)
  const [paramTargets, selectedParamTarget, setParamTarget] =
    useParamTargets(searchSpace)
  const [logYScale, setLogYScale] = useState(false)
  const [filterPrunedTrials, setFilterPrunedTrials] = useState(false)

  const trials = useFilteredTrials(
    study,
    selectedParamTarget !== null
      ? [selectedObjective, selectedParamTarget]
      : [selectedObjective],
    filterPrunedTrials
  )
  // The GP is fitted to the objective of a single-objective study.
  const gpProfilesShown =
    study?.directions.length === 1 && selectedObjective.kind === "objective"
      ? gpProfiles
      : undefined
  const isDarkMode = theme.palette.mode === "dark"

  // biome-ignore lint/correctness/useExhaustiveDependencies: <explanation>
  useEffect(() => {
    if (graphComponentState !== "componentWillMount") {
      plotSlice(
        trials,
        selectedObjective,
        selectedParamTarget,
        searchSpace.find((s) => s.name === selectedParamTarget?.key) || null,
        logYScale,
        colorThemeUsed,
        gpProfilesShown,
        isDarkMode
      )?.then(notifyGraphDidRender)
    }
  }, [
    trials,
    selectedObjective,
    searchSpace,
    selectedParamTarget,
    logYScale,
    colorThemeUsed,
    graphComponentState,
    gpProfilesShown,
    isDarkMode,
  ])

  const handleObjectiveChange = (event: SelectChangeEvent<string>) => {
    setObjectiveTarget(event.target.value)
  }

  const handleSelectedParam = (e: SelectChangeEvent<string>) => {
    setParamTarget(e.target.value)
  }

  const handleLogYScaleChange = () => {
    setLogYScale((cur) => !cur)
  }

  const handleFilterPrunedTrialsChange = () => {
    setFilterPrunedTrials((cur) => !cur)
  }

  return (
    <Grid container direction="row">
      <Grid
        item
        xs={3}
        container
        direction="column"
        gap={2}
        sx={{ paddingRight: theme.spacing(2) }}
      >
        <Typography
          variant="h6"
          sx={{ margin: "1em 0", fontWeight: theme.typography.fontWeightBold }}
        >
          Slice
        </Typography>
        {objectiveTargets.length !== 1 && (
          <FormControl component="fieldset">
            <FormLabel component="legend">Objective:</FormLabel>
            <Select
              value={selectedObjective.identifier()}
              onChange={handleObjectiveChange}
            >
              {objectiveTargets.map((t, i) => (
                // biome-ignore lint/suspicious/noArrayIndexKey: <explanation>
                <MenuItem value={t.identifier()} key={i}>
                  {t.toLabel(study?.metric_names)}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        )}
        {paramTargets.length !== 0 && selectedParamTarget !== null && (
          <FormControl component="fieldset">
            <FormLabel component="legend">Parameter:</FormLabel>
            <Select
              value={selectedParamTarget.identifier()}
              onChange={handleSelectedParam}
            >
              {paramTargets.map((t, i) => (
                // biome-ignore lint/suspicious/noArrayIndexKey: <explanation>
                <MenuItem value={t.identifier()} key={i}>
                  {t.toLabel()}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        )}
        <FormControl component="fieldset">
          <FormLabel component="legend">Log y scale:</FormLabel>
          <Switch
            checked={logYScale}
            onChange={handleLogYScaleChange}
            value="enable"
          />
        </FormControl>
        <FormControl component="fieldset">
          <FormLabel component="legend">Filter out pruned trials:</FormLabel>
          <Switch
            checked={filterPrunedTrials}
            onChange={handleFilterPrunedTrialsChange}
            value="enable"
          />
        </FormControl>
        {extraControls}
      </Grid>
      <Grid item xs={9}>
        <GraphContainer
          plotDomId={domId}
          graphComponentState={graphComponentState}
        />
      </Grid>
    </Grid>
  )
}

const formatNumber = (value: number): string =>
  Number.isInteger(value)
    ? value.toString()
    : Number(value.toPrecision(4)).toString()

const percent = (level: number): number => Math.round(level * 100)

const levelName = (level: number): string =>
  level === 0.5 ? "GP median" : `GP ${percent(level)}%`

// A branch of the study that has a profile of the parameter on the plot.
type DrawnBranch = {
  branch: Optuna.GpBranch
  // The branch's place in the server's list, which its colour and its marker go by.
  index: number
  profile: Optuna.GpProfile
  // Where the values of the profile are on the x axis.
  xs: number[]
}

const branchRgb = (index: number, isDarkMode: boolean): string =>
  (isDarkMode ? GP_BRANCH_RGB_DARK : GP_BRANCH_RGB)[index] ?? GP_BRANCH_RGB_REST

const branchSymbol = (index: number): string =>
  GP_BRANCH_SYMBOLS[index % GP_BRANCH_SYMBOLS.length]

// The legend lists the traces of a branch together, under the branch's label, when the study has
// several branches.
const legendGroup = (
  branch: Optuna.GpBranch,
  several: boolean
): Partial<plotly.PlotData> =>
  several
    ? { legendgroup: branch.label, legendgrouptitle: { text: branch.label } }
    : {}

// The key of the trials that sample the parameters.
const paramsKey = (names: string[]): string => [...names].sort().join("\u0000")

// The level whose best point is the optimum: its line is the thick one, and the optimum is marked
// on it. The median when the server gives a level that the profiles do not draw.
const optimumLevel = (gpProfiles: Optuna.GpProfiles): number => {
  const chosen = gpProfiles.quantile_levels.indexOf(gpProfiles.optimum_quantile)
  return chosen !== -1 ? chosen : (gpProfiles.quantile_levels.length - 1) / 2
}

// The traces of a branch's GP profile: those to draw below the trials and those to draw above
// them. In a study with several branches, the optimum of each is a star in the branch's colour:
// a filled one for the study's overall optimum, an open one for the others.
const gpTraces = (
  gpProfiles: Optuna.GpProfiles,
  drawn: DrawnBranch,
  paramLabel: string,
  yExtent: [number, number],
  isDarkMode: boolean,
  several: boolean,
  boxWidth: number | undefined
): { below: plotly.Data[]; above: plotly.Data[] } => {
  const { branch, profile, xs } = drawn
  const levels = gpProfiles.quantile_levels
  const n = levels.length
  const middle = (n - 1) / 2
  const selected = optimumLevel(gpProfiles)
  const rgb = branchRgb(drawn.index, isDarkMode)
  const colour = `rgb(${rgb})`
  const surface = isDarkMode ? GP_SURFACE_DARK : GP_SURFACE
  const group = legendGroup(branch, several)
  const ofBranch = several ? ` · ${branch.label}` : ""
  const optimumName =
    several && branch.overall ? "Overall GP optimum" : "GP optimum"
  const optimumMark = !several
    ? {
        symbol: "star",
        size: 14,
        color: GP_OPTIMUM_COLOR,
        line: { color: surface, width: 1 },
      }
    : branch.overall
      ? {
          symbol: "star",
          size: 18,
          color: colour,
          line: { color: surface, width: 1.5 },
        }
      : {
          symbol: "star-open",
          size: 14,
          color: colour,
          line: { color: colour, width: 2 },
        }
  const below: plotly.Data[] = []
  const above: plotly.Data[] = []
  if (branch.optimum === null) {
    return { below, above }
  }
  const atOptimum = branch.optimum.quantiles

  if (profile.labels !== null) {
    if (n !== 5) {
      // A box has five marks.
      return { below, above }
    }
    below.push({
      type: "box",
      x: xs,
      lowerfence: profile.quantiles[0],
      q1: profile.quantiles[1],
      median: profile.quantiles[2],
      q3: profile.quantiles[3],
      upperfence: profile.quantiles[4],
      name: `GP ${levels.map(percent).join("/")}%`,
      marker: { color: colour },
      fillcolor: `rgba(${rgb}, ${GP_INNER_OPACITY})`,
      line: { color: colour },
      ...(boxWidth !== undefined ? { width: boxWidth } : {}),
      ...group,
    } as plotly.Data)
    const best = profile.values.findIndex((v) => v === profile.optimum_value)
    if (best !== -1) {
      const name = `${optimumName} ${profile.labels[best]}`
      above.push({
        type: "scatter",
        x: [xs[best]],
        y: [profile.quantiles[selected][best]],
        mode: "markers",
        marker: optimumMark,
        name: name,
        hovertemplate: `${paramLabel} ${profile.labels[best]}: %{y:.4g}<extra>${name}${ofBranch}</extra>`,
        ...group,
      } as plotly.Data)
    }
    return { below, above }
  }

  if (xs.length === 1) {
    // A parameter with one value in the branch: the estimate at the optimum stands at it, its
    // quantiles as bars.
    const median = profile.quantiles[Math.floor(middle)][0]
    const bar = (i: number, thickness: number): plotly.Data =>
      ({
        type: "scatter",
        x: xs,
        y: [median],
        mode: "markers",
        marker: { color: colour, size: 1 },
        error_y: {
          type: "data",
          symmetric: false,
          array: [profile.quantiles[n - 1 - i][0] - median],
          arrayminus: [median - profile.quantiles[i][0]],
          color: colour,
          thickness: thickness,
          width: 0,
        },
        name: `GP ${percent(levels[i])}-${percent(levels[n - 1 - i])}%`,
        hoverinfo: "skip",
        ...group,
      }) as plotly.Data
    const nBars = Math.floor(n / 2)
    for (let i = 0; i < nBars; i++) {
      below.push(bar(i, 2 + 4 * i))
    }
    if (Number.isInteger(selected)) {
      const name = `${optimumName} ${formatNumber(xs[0])}`
      above.push({
        type: "scatter",
        x: xs,
        y: [atOptimum[selected]],
        mode: "markers",
        marker: optimumMark,
        name: name,
        hovertemplate: `${paramLabel} %{x}: %{y:.4g}<extra>${name}${ofBranch}</extra>`,
        ...group,
      } as plotly.Data)
    }
    return { below, above }
  }

  const nBands = Math.floor(n / 2)
  for (let i = 0; i < nBands; i++) {
    // The innermost band is the most opaque.
    const opacity =
      nBands === 1
        ? GP_INNER_OPACITY
        : GP_OUTER_OPACITY +
          ((GP_INNER_OPACITY - GP_OUTER_OPACITY) * i) / (nBands - 1)
    below.push(
      {
        type: "scatter",
        x: xs,
        y: profile.quantiles[n - 1 - i],
        mode: "lines",
        line: { width: 0 },
        showlegend: false,
        hoverinfo: "skip",
        ...group,
      } as plotly.Data,
      {
        type: "scatter",
        x: xs,
        y: profile.quantiles[i],
        mode: "lines",
        line: { width: 0 },
        fill: "tonexty",
        fillcolor: `rgba(${rgb}, ${opacity})`,
        name: `GP ${percent(levels[i])}-${percent(levels[n - 1 - i])}%`,
        hoverinfo: "skip",
        ...group,
      } as plotly.Data
    )
  }
  const line = (level: number, width: number): plotly.Data =>
    ({
      type: "scatter",
      x: xs,
      y: profile.quantiles[level],
      mode: "lines",
      line: { color: colour, width: width },
      name: levelName(levels[level]),
      hovertemplate: `${paramLabel} %{x}: %{y:.4g}<extra>${levelName(
        levels[level]
      )}${ofBranch}</extra>`,
      ...group,
    }) as plotly.Data
  if (Number.isInteger(middle)) {
    above.push(line(middle, selected === middle ? 2 : 1))
  }
  if (Number.isInteger(selected) && selected !== middle) {
    above.push(line(selected, 2))
  }
  if (profile.optimum_value !== null) {
    const optimumText = `${optimumName} ${formatNumber(profile.optimum_value)}`
    // A trace rather than a shape: a shape on a log axis takes log10 coordinates.
    above.push({
      type: "scatter",
      x: [profile.optimum_value, profile.optimum_value],
      y: yExtent,
      mode: "lines",
      line: {
        color: several ? colour : GP_OPTIMUM_COLOR,
        dash: "dash",
        width: 1,
      },
      name: optimumText,
      // With several branches, the star stands for the optimum in the legend.
      showlegend: !several,
      hoverinfo: "skip",
      ...group,
    } as plotly.Data)
    if (Number.isInteger(selected)) {
      const name = `${levelName(levels[selected])} at the GP optimum`
      above.push({
        type: "scatter",
        x: [profile.optimum_value],
        y: [atOptimum[selected]],
        mode: "markers",
        marker: optimumMark,
        name: several ? optimumText : name,
        showlegend: several,
        hovertemplate: `${paramLabel} %{x}: %{y:.4g}<extra>${name}${ofBranch}</extra>`,
        ...group,
      } as plotly.Data)
    }
  }
  return { below, above }
}

const plotSlice = (
  trials: Optuna.Trial[],
  objectiveTarget: Target,
  selectedParamTarget: Target | null,
  selectedParamSpace: Optuna.SearchSpaceItem | null,
  logYScale: boolean,
  colorTheme: Partial<Plotly.Template>,
  gpProfiles: Optuna.GpProfiles | undefined,
  isDarkMode: boolean
) => {
  if (document.getElementById(domId) === null) {
    return
  }

  const layout: Partial<plotly.Layout> = {
    margin: {
      l: 50,
      t: 0,
      r: 50,
      b: 0,
    },
    xaxis: {
      title: selectedParamTarget?.toLabel() || "",
      type:
        selectedParamSpace !== null && isLogScale(selectedParamSpace)
          ? "log"
          : "linear",
      gridwidth: 1,
      automargin: true,
    },
    yaxis: {
      title: "Objective Value",
      type: logYScale ? "log" : "linear",
      gridwidth: 1,
      automargin: true,
    },
    showlegend: false,
    uirevision: "true",
    template: colorTheme,
  }
  const branches = gpProfiles?.branches ?? []
  // A study whose trials sample different sets of parameters has a fit for each set.
  const several = branches.length > 1
  // The branches that have a profile of the parameter: those whose trials sample it.
  const profiled = branches.flatMap((branch, index) => {
    const profile =
      selectedParamSpace === null
        ? undefined
        : branch.profiles.find((p) => p.name === selectedParamSpace.name)
    return profile === undefined ? [] : [{ branch, index, profile }]
  })
  if (
    selectedParamSpace === null ||
    selectedParamTarget === null ||
    // The profile is drawn even when the caller keeps no trial of the study.
    (trials.length === 0 && profiled.length === 0)
  ) {
    return plotly.react(domId, [], layout)
  }

  const feasibleTrials: Optuna.Trial[] = []
  const infeasibleTrials: Optuna.Trial[] = []
  // biome-ignore lint/complexity/noForEach: <explanation>
  trials.forEach((t) => {
    if (t.constraints.every((c) => c <= 0)) {
      feasibleTrials.push(t)
    } else {
      infeasibleTrials.push(t)
    }
  })

  const feasibleObjectiveValues: number[] = feasibleTrials.map(
    (t) => objectiveTarget.getTargetValue(t) as number
  )
  const infeasibleObjectiveValues: number[] = infeasibleTrials.map(
    (t) => objectiveTarget.getTargetValue(t) as number
  )

  const feasibleValues = feasibleTrials.map(
    (t) => selectedParamTarget.getTargetValue(t) as number
  )
  const infeasibleValues = infeasibleTrials.map(
    (t) => selectedParamTarget.getTargetValue(t) as number
  )
  const isCategorical =
    selectedParamSpace.distribution.type === "CategoricalDistribution"
  // Where the categories are on the x axis.
  const tickItems: Record<string, number> = {}
  if (!isCategorical) {
    layout.xaxis = {
      title: selectedParamTarget.toLabel(),
      type: isLogScale(selectedParamSpace) ? "log" : "linear",
      gridwidth: 1,
      automargin: true, // Otherwise the label is outside of the plot
    }
  } else {
    for (const t of trials) {
      const trialParam = t.params.find(
        (p) => p.name === selectedParamSpace.name
      ) as Optuna.TrialParam
      const exValue = trialParam.param_external_value
      const inValue = trialParam.param_internal_value
      if (!(exValue in tickItems)) {
        tickItems[exValue] = inValue
      }
    }
    // The profiles cover the categories that no trial of the caller has.
    for (const { profile } of profiled) {
      profile.labels?.forEach((label, i) => {
        if (!(label in tickItems)) {
          tickItems[label] = profile.values[i]
        }
      })
    }
    const entries = Object.entries(tickItems)
    entries.sort((a, b) => a[1] - b[1])

    layout.xaxis = {
      title: selectedParamTarget.toLabel(),
      type: "linear",
      gridwidth: 1,
      tickvals: entries.map(([_, inValue]) => inValue),
      ticktext: entries.map(([exValue]) => exValue),
      automargin: true, // Otherwise the label is outside of the plot
    }
  }

  // The boxes of the branches that share a category stand side by side, each branch's trials over
  // its own box.
  const places = profiled.flatMap(({ profile }) => profile.values)
  const sideBySide =
    isCategorical && new Set(places).size < places.length ? profiled.length : 1
  const boxWidth =
    sideBySide > 1 ? (GP_BOXES_WIDTH / sideBySide) * 0.9 : undefined
  const shiftOf = new Map<number, number>()
  profiled.forEach(({ index }, i) => {
    shiftOf.set(
      index,
      sideBySide > 1
        ? (i - (sideBySide - 1) / 2) * (GP_BOXES_WIDTH / sideBySide)
        : 0
    )
  })
  const drawn: DrawnBranch[] = profiled.map(({ branch, index, profile }) => ({
    branch,
    index,
    profile,
    xs: (
      profile.labels?.map((label) => tickItems[label]) ?? profile.values
    ).map((x) => x + (shiftOf.get(index) ?? 0)),
  }))

  const trialMarker = {
    colorscale:
      drawn.length === 0
        ? "Blues"
        : isDarkMode
          ? GP_TRIAL_COLORSCALE_DARK
          : GP_TRIAL_COLORSCALE,
    reversescale: drawn.length === 0,
    colorbar: {
      title: { text: "Trial" },
    },
  }
  const trace: plotly.Data[] = []
  if (!several || drawn.length === 0) {
    trace.push(
      {
        type: "scatter",
        x: infeasibleValues,
        y: infeasibleObjectiveValues,
        mode: "markers",
        name: "Infeasible Trial",
        showlegend: infeasibleTrials.length > 0,
        marker: {
          color: "#cccccc",
          reversescale: true,
        },
      },
      {
        type: "scatter",
        x: feasibleValues,
        y: feasibleObjectiveValues,
        mode: "markers",
        name: "Feasible Trial",
        marker: {
          ...trialMarker,
          color: feasibleTrials.map((t) => t.number),
          line: {
            color: "Grey",
            width: 0.5,
          },
        },
      }
    )
  } else {
    // The trials of each branch have the branch's marker, the feasible ones outlined in the
    // colour of its band. A trial of no branch, such as a pruned one, has the plain marker.
    const branchOf = new Map(branches.map((b, i) => [paramsKey(b.params), i]))
    const membersOf = (ofTrials: Optuna.Trial[]) => {
      const members = new Map<number | undefined, number[]>()
      ofTrials.forEach((t, i) => {
        const index = branchOf.get(paramsKey(t.params.map((p) => p.name)))
        const known = members.get(index)
        if (known === undefined) {
          members.set(index, [i])
        } else {
          known.push(i)
        }
      })
      return members
    }
    const feasibleOf = membersOf(feasibleTrials)
    const infeasibleOf = membersOf(infeasibleTrials)
    const numbers = feasibleTrials.map((t) => t.number)
    // One scale of the trial numbers for all the branches.
    const firstNumber = numbers.reduce((a, b) => Math.min(a, b), Infinity)
    const lastNumber = numbers.reduce((a, b) => Math.max(a, b), -Infinity)
    let isFirst = true
    for (const index of [...branches.map((_, i) => i), undefined]) {
      const shift = index === undefined ? 0 : shiftOf.get(index) ?? 0
      const symbol = index === undefined ? "circle" : branchSymbol(index)
      const group =
        index === undefined ? {} : legendGroup(branches[index], several)
      const infeasible = infeasibleOf.get(index)
      if (infeasible !== undefined) {
        trace.push({
          type: "scatter",
          x: infeasible.map((i) => infeasibleValues[i] + shift),
          y: infeasible.map((i) => infeasibleObjectiveValues[i]),
          mode: "markers",
          name: "Infeasible Trial",
          marker: { color: "#cccccc", symbol: symbol },
          ...group,
        } as plotly.Data)
      }
      const feasible = feasibleOf.get(index)
      if (feasible !== undefined) {
        trace.push({
          type: "scatter",
          x: feasible.map((i) => feasibleValues[i] + shift),
          y: feasible.map((i) => feasibleObjectiveValues[i]),
          mode: "markers",
          name: "Feasible Trial",
          marker: {
            ...trialMarker,
            color: feasible.map((i) => numbers[i]),
            cmin: firstNumber,
            cmax: lastNumber,
            showscale: isFirst,
            symbol: symbol,
            line:
              index === undefined
                ? { color: "Grey", width: 0.5 }
                : { color: `rgb(${branchRgb(index, isDarkMode)})`, width: 1 },
          },
          ...group,
        } as plotly.Data)
        isFirst = false
      }
    }
  }
  if (gpProfiles === undefined || drawn.length === 0) {
    return plotly.react(domId, trace, layout)
  }

  const selected = optimumLevel(gpProfiles)
  // The study's overall optimum, when it is of a branch that does not sample the parameter: it
  // has no place along the axis, so a line across the plot shows its level.
  const overall = branches.findIndex((b) => b.overall && b.optimum !== null)
  const overallElsewhere =
    several &&
    overall !== -1 &&
    Number.isInteger(selected) &&
    !drawn.some((d) => d.index === overall)
      ? branches[overall]
      : undefined
  const overallLevel = overallElsewhere?.optimum?.quantiles[selected]

  const ys = [
    ...feasibleObjectiveValues,
    ...infeasibleObjectiveValues,
    ...drawn.flatMap(({ profile }) => [
      ...profile.quantiles[0],
      ...profile.quantiles[profile.quantiles.length - 1],
    ]),
    ...(overallLevel !== undefined ? [overallLevel] : []),
  ]
  const yExtent: [number, number] = [Math.min(...ys), Math.max(...ys)]
  const below: plotly.Data[] = []
  const above: plotly.Data[] = []
  for (const branch of drawn) {
    const traces = gpTraces(
      gpProfiles,
      branch,
      selectedParamTarget.toLabel(),
      yExtent,
      isDarkMode,
      several,
      boxWidth
    )
    below.push(...traces.below)
    above.push(...traces.above)
  }
  if (overallElsewhere !== undefined && overallLevel !== undefined) {
    const xs = [
      ...feasibleValues,
      ...infeasibleValues,
      ...drawn.flatMap((d) => d.xs),
    ]
    const [low, high] = [Math.min(...xs), Math.max(...xs)]
    // A category takes half a step on each side of its place.
    const margin = isCategorical ? 0.5 : 0
    const name = `Overall GP optimum ${formatNumber(overallLevel)}`
    above.push({
      type: "scatter",
      x: [low - margin, high + margin],
      y: [overallLevel, overallLevel],
      mode: "lines",
      line: {
        color: `rgb(${branchRgb(overall, isDarkMode)})`,
        dash: "dot",
        width: 2,
      },
      name: name,
      hovertemplate: `%{y:.4g}<extra>${name} · ${overallElsewhere.label}</extra>`,
      ...legendGroup(overallElsewhere, several),
    } as plotly.Data)
  }
  layout.showlegend = true
  layout.legend = {
    orientation: "h",
    traceorder: several ? "grouped" : "normal",
    x: 0.5,
    xanchor: "center",
    y: -0.2,
  }
  return plotly.react(domId, [...below, ...trace, ...above], layout)
}
