import pytest

from common.logger import Logger


class FakeAgent:
	def save(self, fp):
		fp.write_text('weights')


@pytest.mark.parametrize('keep_until, kept', [(0, [25]), (15, [5, 10, 15, 25]), (100, [5, 10, 15, 20, 25])])
def test_checkpoints_up_to_save_keep_until_stay(tmp_path, keep_until, kept):
	logger = Logger.__new__(Logger) # __init__ starts wandb
	logger._save_agent, logger._model_dir, logger._save_keep_until = True, tmp_path, keep_until
	for step in (5, 10, 15, 20, 25):
		logger.save_checkpoint(FakeAgent(), step)
	assert sorted(int(p.stem.split('_')[1]) for p in tmp_path.iterdir()) == kept
