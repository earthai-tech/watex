# WATex 2.0

Hydrogeophysics and groundwater exploration, with one simple pattern: create, `fit`, read the results.

**Status: in development.** The file readers, the field datasets, resistivity profiling (ERP), vertical sounding (VES), pumping tests and prediction models work.

## Read field data

```python
import watex as wx

profile = wx.read_erp("line1.csv")  # or an Excel file
sounding = wx.read_ves("soundings.xlsx", sounding="SE1")
example = wx.datasets.load_gbalo(line=1)
```

Common column names are recognized. `profile.attrs["log"]` lists what WATex decided.

## Find where to drill on a profile

```python
erp = wx.ResistivityProfiling(constraints={360: "waste site"})
erp.fit("line1.csv")
print(erp.summary())
erp.plot()
```

## Find the layers under a point

```python
ves = wx.VerticalSounding(n_layers=3)
ves.fit("soundings.xlsx", sounding="SE1")
ves.resistivity_, ves.thickness_
print(ves.summary())  # with 95 percent intervals
ves.plot()
```

## Measure the performance of a borehole

```python
wx.specific_capacity(5, static_level=10, dynamic_level=[12, 20, 35])

test = wx.PumpingTest()  # minutes and m3/h by default
test.fit("test.csv", pumping_rate=6)
print(test.summary())
test.long_term_yield(available_drawdown=8, years=10)

steps = wx.StepDrawdownTest().fit("steps.csv")
steps.efficiency(4)
```

`PumpingTest(method=...)` accepts `"theis"`, `"cooper_jacob"` and `"recovery"`.

## Predict at new sites

```python
X, flow = wx.datasets.load_bagoue(return_X_y=True)
X, flow = X[flow > 0], flow[flow > 0]

model = wx.GroundwaterClassifier()  # or GroundwaterRegressor
model.fit(X, wx.flow_classes(flow))
model.predict(X_new)

wx.validate_spatially(
    model,
    X,
    wx.flow_classes(flow),
    places=X[["easting", "northing"]],
    block_size=10_000,
)
```

The last table compares the model with a simple guess, at random sites and in new areas.

## Work on the code

```
pip install -e ".[dev]"
pytest
ruff check .
```
