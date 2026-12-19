"""Run separately after results exist. No GPU or training needed."""

from streamlit.testing.v1 import AppTest

if __name__ == "__main__":
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception, app.exception
    for label in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(label).run()
        assert not app.exception, app.exception
        print(label, "OK", flush=True)
        if label.startswith("02") and app.button:
            app.button[0].click().run()
            assert not app.exception, app.exception
        if label.startswith("05"):
            app.slider[0].set_value(6).run()
            assert not app.exception, app.exception
