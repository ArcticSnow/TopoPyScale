<!-- markdownlint-disable -->

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L0"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

# <kbd>module</kbd> `TopoPyScale.config_wizard`
Interactive `topopyscale init`: asks the keys of a new project one by one in the terminal, checks each answer as it is given, shows what the target variables take, offers the advanced options by group, and writes a short config.yml (the keys that differ from their defaults, each with its help as a comment). It needs nothing but a terminal, so it works over SSH on a server as on a laptop. 

 topopyscale init my_project            # asks for what is not given on the command line  topopyscale init my_project -i         # also when everything is given, with the advanced options 

The keys, their help, groups and defaults come from config_schema.SCHEMA and config_reference.yml (config_ui.py). 

S. Filhol, J. Fiddes and contributors 

**Global Variables**
---------------
- **HELP**

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L314"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>function</kbd> `ui_docs`

```python
ui_docs()
```






---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L29"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

## <kbd>class</kbd> `Wizard`
The questions of a new project. 



**Args:**
 
 - <b>`folder`</b> (Path):  project folder 
 - <b>`ask`</b> (callable):  reads an answer to a prompt (input) 
 - <b>`say`</b> (callable):  writes a line (print) 
 - <b>`given`</b> (dict):  values already given (dotted keys), asked with these as defaults 
 - <b>`advanced`</b> (bool):  go through the advanced options without asking first (None: ask) 

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L41"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.__init__`

```python
__init__(
    folder,
    ask=<built-in function input>,
    say=<built-in function print>,
    given=None,
    advanced=None
)
```








---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L269"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.changed`

```python
changed()
```

The answers that differ from the defaults, and the required keys. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L227"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.config`

```python
config()
```

The configuration of the answers, as a dictionary. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L291"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.copy_in`

```python
copy_in(path, folder)
```

A file into the inputs folder of the project (if it is elsewhere); returns its name. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L49"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.default`

```python
default(key)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L235"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.fix_problems`

```python
fix_problems(rounds=5)
```

Check the whole configuration (keys depending on each other); ask again the keys of a problem. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L221"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.flat_values`

```python
flat_values()
```

Values given, with the climate keys of the selected source as climate.<source> keys. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L207"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.group`

```python
group(title)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L181"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.outputs`

```python
outputs()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L88"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.parse`

```python
parse(key, text)
```

An answer as a value of the key: YAML for numbers, lists, dictionaries and booleans, text otherwise. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L107"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.problems`

```python
problems(key, value)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L148"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.project`

```python
project()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L54"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.question`

```python
question(key, label=None, default=None, check=None, parse=None, show_help=True)
```

Ask one key until the answer is valid; Enter keeps the default. Returns the value. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L118"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.run`

```python
run()
```

Ask the questions, write config.yml. Returns its path. 

---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L163"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.sampling`

```python
sampling()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L135"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.section`

```python
section(title)
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L196"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.show_needs`

```python
show_needs()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L218"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.source`

```python
source()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L279"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.write`

```python
write()
```





---

<a href="https://github.com/ArcticSnow/TopoPyScale/TopoPyScale/config_wizard.py#L139"><img align="right" style="float:right;" src="https://img.shields.io/badge/-source-cccccc?style=flat-square"></a>

### <kbd>method</kbd> `Wizard.yes`

```python
yes(text, default=False)
```






