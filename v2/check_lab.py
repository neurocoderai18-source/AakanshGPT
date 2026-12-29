"""Exercise every dashboard view. Run in a fresh checkout to test without weights."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def exercise():
    app = AppTest.from_file(str(Path("lab_v2.py").resolve()), default_timeout=60).run()

    def check():
        assert not app.exception, [e.message for e in app.exception]
        assert app.title

    check()
    choices = app.sidebar.radio[0].options
    assert len(choices) == 16
    for i, label in enumerate(choices, 1):
        app.sidebar.radio[0].set_value(label).run()
        check()
        assert app.title[0].value == ("AakanshGPT Lab" if i == 1 else label[2:].strip())
        if i == 1:
            assert len(app.metric) == 4
            app.radio[0].set_value("final")
            app.radio[1].set_value("selected")
            app.selectbox[0].set_value("base_classic_71")
            app.slider[0].set_value(2).run()
            check()
            assert len(app.dataframe) == 2
        if i == 2:
            if app.toggle[0].value:
                app.slider[3].set_value(8)
                app.button[0].click().run()
                check()
                assert len(app.text) == 2
                app.toggle[0].set_value(False).run()
                check()
            assert len(app.text) == 2 and app.info
        if i == 4:
            app.text_area[0].set_value("The dog").run()
            check()
            app.selectbox[0].set_value(max(map(int, app.selectbox[0].options))).run()
            check()
        if i == 7:
            app.slider[0].set_value(6)
            app.slider[1].set_value(6).run()
            check()
        print(label, "OK")
    print("Checkpoints present", Path("checkpoints/v2/base_modern.pt").is_file())


if __name__ == "__main__":
    exercise()
