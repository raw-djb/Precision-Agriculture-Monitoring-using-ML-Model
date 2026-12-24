import eda_general
import eda_spatial
import eda_temporal

for step in (eda_general, eda_temporal, eda_spatial):
    print("running", step.__name__, flush=True)
    step.run()
