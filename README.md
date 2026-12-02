<h1>UAIBot</h1>

<p align="center">
    <img src="https://viniciusmgn.github.io/aulas_manipuladores/presentation/images/aula1/logouaibot.svg" alt="UAIBot Logo"/>
</p>

[![PyPI Version](https://img.shields.io/pypi/v/uaibot?logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/uaibot/)
[![GitHub Package Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FUAIbot%2FUAIbotPy%2Frefs%2Fheads%2Fmain%2Fpyproject.toml&query=%24.project.version&prefix=v&logo=github&label=GitHub&labelColor=gray&color=blue)](https://github.com/UAIbot/UAIbotPy)
<!-- For testing only
[![GitHub Package Version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Ffbartelt%2FUAIbotPy%2Ffeature%2Fpython-support%2Fpyproject.toml&query=%24.project.version&prefix=v&logo=github&label=GitHub&labelColor=gray&color=blue)](https://github.com/UAIbot/UAIbotPy) -->


<h2>Introduction</h2>

UAIBot is a web-based Python robotic simulator developed by <strong>Vinicius Mariano Gonçalves</strong>  (Electrical Engineering Department, Federal University of Minas Gerais, Brazil) and his students. 

While teaching robotics, I used many different desktop-based simulators with my students (such as CoppeliaSim and Matlab Toolboxes). However, I realized that students nowadays are much more used to web-based applications. This is why I, together with my students, came up with the idea of creating a simulator with the following goals:

<ul>
  <li>It can be used in a web browser if the student desires.</li>
  <li>Programming should be done in a language that most students already know or have some interest in learning, i.e., they should not be forced to learn a very specific language to use this simulator. Nowadays, the language that better fits these requirements is <strong>Python</strong>.  </li>
  <li>It should be easy to set up and simple to use.</li>
  <li>For didactic purposes, it should be a <strong>low-level</strong> simulator. This means that is up to the user to simulate everything, with the help of the functions/interfaces from the simulator. Since everything is under the user's control, if something goes awry it is easier to pinpoint what is wrong.</li>
  
</ul>

Guided by these goals, me and my student [Johnata Brayan](http://setpointcapybara.com/site/) came, in January 2022,  with the idea of creating <strong>UAIBot</strong>.
It is focused, so far, on <strong>open-chain serial robotic manipulators</strong>, although there is some limited support already for other kind of robots.

<h2>How it works</h2>

A Python library is used to code everything. First, it is used to <strong>set up the scenario</strong> (robots and other objects). Then, it is up to the user to explicitly compute each object's movement using the provided interfaces, creating <strong>animation frames</strong> for each one of them.  Then the user <strong> creates the interactive animation</strong> as a HTML file, that can be shared and even embedded in a Web Page for didactic purposes.

So, in UAIBot, all the simulation is first created (the computations take place) and the animation is displayed!

Examples of HTML simulations made using UAIBot can be seen [here](https://viniciusmgn.github.io/aulas_manipuladores/presentation/images/aula1/democontrole1.html) , [here](https://viniciusmgn.github.io/aulas_manipuladores/presentation/images/aula5/anim9.html) and [here](https://viniciusmgn.github.io/aulas_manipuladores/presentation/images/aula1/democontrole2.html).

The animations are displayed using [Three.js](https://threejs.org/), in JavaScript. So the Python code automatically generates the JavaScript code to set up the animation that was coded using Python. In fact, UAIBot wraps in Python many of Three.js' functions, allowing us to use many of Three.js' features to visually customize the simulation.

<h2>Getting started</h2>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1i3sxpV_DvVr_WH3vPFoN-ZPSP0ktpFlx?usp=sharing)

It is easier to start using UAIBot in a web browser. We will use [GoogleColab](https://colab.research.google.com/) since it allows us to run Python code in a web browser.

Open a new notebook. Now, we need to install UAIBot in the GoogleColab servers. This can be done by simply running the following commands:

```python
!pip install uaibot
```

After it is done, we test if it is working by running the following command

```python
import uaibot as ub

sim = ub.Demo.constrained_control_demo_1()
```

This will generate a simulation that was already pre-coded into UAIbot. It will return the simulation variable (sim) and automatically run the animation for you!

If you want to run the simulation again, you don't need to compute it again. Just run <strong>sim.run()</strong>.

Note that you will need to reinstall UAIBot every time you open GoogleColab since the virtual machine created for you will be deleted.

<h2>Using in desktop-based IDE's</h2>

You can install the UAIBot package locally in your machine. **You will need Python 3.11**. We suggested creating a brand new environment and then install it using the terminal

```python
>>pip install uaibot
```

The <strong>sim.run()</strong> may not work in some IDEs. In that case, you need to save the simulation as a HTML file:

```python
import uaibot as ub

sim = ub.Demo.constrained_control_demo_1()
sim.save('C:\\','test_uaibot')
```

This will save the file <strong>test_uaibot.html</strong> in your C: directory. You can then just open and visualize it. You can share just this file with your friends as well, it usually will be a small file. Since much of the information (as 3D models) is stored in a web server, <strong>in order to visualize the file an internet connection is required</strong>.

<h2>How to use the simulator</h2>

Please see the [UAIBot documentation](http://uaibot.github.io/).

If you know Portuguese, you can also see my [Robotic Manipulator course](https://viniciusmgn.github.io/aulas_manipuladores), which uses UAIBot.

<h2>Robot definitions</h2>

```python
from uaibot import AUV, Manipulator, Robot, UAV

crazyflie = Robot.create_crazyflie(name="cf")
x500 = UAV.create_x500(dt=0.005)
omnicopter = UAV.create_omnicopter(visual=False)

robot = Robot.from_json("robot.json", name="demo")
arm = Manipulator.from_dict({"links": [{"a": 0.25, "joint_type": 0}]})
rov = AUV.from_dict({"parameters": {"dt": 0.02}})
```

`Robot.from_json` and `Robot.from_dict` accept `"type": "manipulator"`,
`"uav"`, or `"auv"`. The concrete classes infer their type. Existing UAV
preset files with a `rotors` array are also accepted. The factory
definitions are in `uaibot/robot/models`.

- Manipulators take ordered DH `links` with `theta`, `d`, `alpha`, `a`,
  and `joint_type` (0 revolute, 1 prismatic). A link can have `meshes` and
  `collision_objects` with `type` set to `ball`, `box` or `cylinder` and
  the corresponding constructor dimensions. The definition can include
  `q0`, `joint_limits` (`null` for an unbounded endpoint), and a
  `dynamics` object with the arguments to `configure_dynamics`.
- UAV and AUV definitions can include a `parameters` object with fields
  from their native parameter class, and an initial inertial `twist`.
  The UAV preset format also accepts rotor geometry, thrust limits, lag
  and separate visual poses, as shown in the bundled JSON files.
- For all three classes, top-level `meshes` describe the body or base.
  A mesh can specify `url`, `scale`, a 4×4 local `htm`, and
  `material` (a `MeshMaterial` options object, or an OBJ's MTL `url`).
  Relative paths are based on the JSON file's directory. Set `asset_base`
  to override that directory or to locate assets for `from_dict`.
  Use `visual=False` to omit visual meshes.

The Crazyflie visuals are from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/bitcraze_crazyflie_2) and the dynamics use the [Gym-PyBullet-Drones CF2X URDF](https://github.com/learnsyslab/gym-pybullet-drones/blob/781e4340fd1a83d643ae8f874b9ec0172d0a99d3/gym_pybullet_drones/assets/cf2x.urdf).
The X500 and Omnicopter presets use the [PX4 Gazebo X500](https://github.com/PX4/PX4-gazebo-models/tree/e5997f455e33ec071c7c677fc59a65781de496a4/models/x500_base) and [PX4 Gazebo Classic Omnicopter](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/ab7dbc572b4519238f8263ef4a288e6eb80a6076/models/omnicopter) data and meshes.
Upstream asset notices are in `uaibot/robot/models/licenses`.

<h2>Why "UAIBot"?</h2>

"Uai" is an interjection commonly used by mineiros, that is, people who were born in the state of Minas Gerais, Brazil. It is one of the regional symbols of Minas Gerais. It is pronounced like the English "why" and has roughly the same meaning, used when mineiros are confused or in doubt. Indeed, some linguistic researchers think that the origin of this interjection is exactly the English word "why".

<h2>What is exactly the logo of "UAIBot"???</h2>

It is supposed to be a robotic manipulator in front of a mountain. Mountains, along with the aforementioned "Uai", are one of the symbols of the state of Minas Gerais, Brazil.

<h2>Collaborators</h2>

[Johnata Brayan](http://setpointcapybara.com/site/) (Electrical Engineering student, UFMG)<br>
Felipe Bartelt (PhD student, UFMG)<br>

## Contributing
We welcome contributions! Please read our [Contribution Guidelines](.github/CONTRIBUTING.md) before submitting changes.
