import unittest
from data_tools.training import grouped_split, prepare_training_bundle

class TrainingPreparationTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"x":float(i),"y":float(i*2),"case":f"case_{i//3}"} for i in range(30)]

    def test_groups_do_not_cross_partitions(self):
        split=grouped_split(self.rows,"case",seed=3)
        group_sets={k:{self.rows[i]["case"] for i in v} for k,v in split.items()}
        self.assertFalse(group_sets["train"] & group_sets["validation"])
        self.assertFalse(group_sets["train"] & group_sets["test"])
        self.assertFalse(group_sets["validation"] & group_sets["test"])

    def test_normalization_fit_on_train_and_shapes(self):
        bundle=prepare_training_bundle(self.rows,input_columns=["x"],target_columns=["y"],group_column="case",seed=3)
        self.assertEqual(bundle.x_train.shape[1],1)
        self.assertEqual(bundle.y_test.shape[1],1)
        self.assertEqual(bundle.manifest["normalization"]["fit_on"],"train_only")

    def test_log_transform_rejects_nonpositive(self):
        rows=[{"x":0.0,"y":1.0,"case":"a"},{"x":1.0,"y":2.0,"case":"b"},{"x":2.0,"y":3.0,"case":"c"}]
        with self.assertRaises(ValueError):
            prepare_training_bundle(rows,input_columns=["x"],target_columns=["y"],group_column="case",transform_log10=["x"])

if __name__=="__main__": unittest.main()
