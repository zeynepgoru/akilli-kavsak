import os
import subprocess
import sys

# XML file contents
NODES_XML = """<nodes>
    <node id="center" x="0.0" y="0.0" type="traffic_light"/>
    <node id="north" x="0.0" y="200.0" type="priority"/>
    <node id="south" x="0.0" y="-200.0" type="priority"/>
    <node id="east" x="200.0" y="0.0" type="priority"/>
    <node id="west" x="-200.0" y="0.0" type="priority"/>
</nodes>
"""

EDGES_XML = """<edges>
    <edge id="N2C" from="north" to="center" numLanes="2" speed="13.89"/>
    <edge id="C2N" from="center" to="north" numLanes="2" speed="13.89"/>
    <edge id="S2C" from="south" to="center" numLanes="2" speed="13.89"/>
    <edge id="C2S" from="center" to="south" numLanes="2" speed="13.89"/>
    <edge id="E2C" from="east" to="center" numLanes="2" speed="13.89"/>
    <edge id="C2E" from="center" to="east" numLanes="2" speed="13.89"/>
    <edge id="W2C" from="west" to="center" numLanes="2" speed="13.89"/>
    <edge id="C2W" from="center" to="west" numLanes="2" speed="13.89"/>
</edges>
"""

ROUTES_XML = """<routes>
    <!-- Define vehicle types -->
    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="13.89" guiShape="passenger"/>
    <vType id="truck" accel="1.2" decel="3.5" sigma="0.5" length="12.0" minGap="3.0" maxSpeed="10.0" guiShape="truck"/>
    <vType id="bus" accel="1.2" decel="3.5" sigma="0.5" length="12.0" minGap="3.0" maxSpeed="10.0" guiShape="bus"/>
    <vType id="motorcycle" accel="4.0" decel="6.0" sigma="0.5" length="2.0" minGap="1.5" maxSpeed="15.0" guiShape="motorcycle"/>

    <!-- Define routes -->
    <route id="r_kuzey_guney" edges="N2C C2S"/>
    <route id="r_guney_kuzey" edges="S2C C2N"/>
    <route id="r_dogu_bati" edges="E2C C2W"/>
    <route id="r_bati_dogu" edges="W2C C2E"/>
    <route id="r_kuzey_bati" edges="N2C C2W"/>
    <route id="r_guney_dogu" edges="S2C C2E"/>
    <route id="r_dogu_kuzey" edges="E2C C2N"/>
    <route id="r_bati_guney" edges="W2C C2S"/>

    <!-- Spawn flows of vehicles -->
    <flow id="f_kuzey_guney" type="car" route="r_kuzey_guney" begin="0" end="3600" period="10" departSpeed="max"/>
    <flow id="f_guney_kuzey" type="car" route="r_guney_kuzey" begin="0" end="3600" period="12" departSpeed="max"/>
    <flow id="f_dogu_bati" type="truck" route="r_dogu_bati" begin="0" end="3600" period="20" departSpeed="max"/>
    <flow id="f_bati_dogu" type="bus" route="r_bati_dogu" begin="0" end="3600" period="25" departSpeed="max"/>
    <flow id="f_kuzey_bati" type="motorcycle" route="r_kuzey_bati" begin="0" end="3600" period="15" departSpeed="max"/>
    <flow id="f_guney_dogu" type="car" route="r_guney_dogu" begin="0" end="3600" period="18" departSpeed="max"/>
    <flow id="f_dogu_kuzey" type="car" route="r_dogu_kuzey" begin="0" end="3600" period="22" departSpeed="max"/>
    <flow id="f_bati_guney" type="car" route="r_bati_guney" begin="0" end="3600" period="16" departSpeed="max"/>
</routes>
"""

VIEW_XML = """<viewsettings>
    <scheme name="real world"/>
    <delay value="100"/>
</viewsettings>
"""

CONFIG_XML = """<configuration>
    <input>
        <net-file value="kavsak.net.xml"/>
        <route-files value="kavsak.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="3600"/>
    </time>
    <gui_only>
        <gui-settings-file value="kavsak.view.xml"/>
    </gui_only>
</configuration>
"""

def write_file(filename, content):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Yazdirildi: {filename}")

def main():
    # Change directory to the folder containing this script to output XMLs there
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"Directory changed to: {script_dir}")
    print("SUMO Konfigurasyon Dosyalari Olusturuluyor...")
    
    # Write files
    write_file("kavsak.nod.xml", NODES_XML)
    write_file("kavsak.edg.xml", EDGES_XML)
    write_file("kavsak.rou.xml", ROUTES_XML)
    write_file("kavsak.view.xml", VIEW_XML)
    write_file("kavsak.sumocfg", CONFIG_XML)
    
    # Try compiling network file using netconvert
    print("\nKavsak agi (kavsak.net.xml) derlenmeye calisiliyor...")
    
    # Find netconvert path
    netconvert_cmd = "netconvert"
    if "SUMO_HOME" in os.environ:
        netconvert_path = os.path.join(os.environ["SUMO_HOME"], "bin", "netconvert")
        if os.path.exists(netconvert_path) or os.path.exists(netconvert_path + ".exe"):
            netconvert_cmd = netconvert_path

    try:
        cmd = [
            netconvert_cmd,
            "-n", "kavsak.nod.xml",
            "-e", "kavsak.edg.xml",
            "-o", "kavsak.net.xml"
        ]
        print(f"Calistirilan komut: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("BASARILI: kavsak.net.xml basariyla derlendi!")
        else:
            print("HATA: netconvert derleme hatasi verdi:")
            print(result.stderr)
    except FileNotFoundError:
        print("\nnetconvert bulunamadi! Lutfen SUMO kurulumunu kontrol edin veya SUMO_HOME ortam degiskenini ayarlayın.")
        print("Alternatif olarak, terminalden su komutu elle calistirabilirsiniz:")
        print("netconvert -n kavsak.nod.xml -e kavsak.edg.xml -o kavsak.net.xml")

if __name__ == "__main__":
    main()
