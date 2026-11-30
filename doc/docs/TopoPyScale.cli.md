<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/cli.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.cli`
Command line of TopoPyScale. 

 topopyscale init [FOLDER] [--dem DEM --start DATE --end DATE] [--epsg N] [--clusters N | --points CSV] [-i]  topopyscale check [CONFIG] [--set KEY=VALUE ...]  topopyscale status [CONFIG] [--set KEY=VALUE ...]  topopyscale run [CONFIG] [--until STEP] [--from STEP] [--start DATE] [--end DATE] [--cores N] [--set KEY=VALUE ...] 

init asks in the terminal for what is not given (and for everything, with the advanced options, with -i). CONFIG defaults to ./config.yml. The project folder is the folder of CONFIG, unless project.directory is set. --set takes dotted keys of config.yml, with values read as YAML (--set sampling.toposub.n_clusters=60 --set outputs.exports=[netcdf,fsm]). The same is available as python -m TopoPyScale. 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **DOCS**
- **STEPS**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/cli.py#L29"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `main`

```python
main(argv=None)
```

Entry point of the topopyscale command. Returns the exit code: 0 on success, 2 for an invalid config. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/cli.py#L89"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `overrides_from`

```python
overrides_from(args)
```

Overrides of the config from --set, --start, --end and --cores. 


---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/cli.py#L114"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `config_text`

```python
config_text(
    dem,
    epsg,
    start,
    end,
    clusters=50,
    points=None,
    name_column='name',
    cores=1
)
```

A short config.yml: the keys without a default, and the ones most projects change. 


