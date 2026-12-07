import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_evaluation import feature_columns, preprocessing, classifiers, regressors
from analysis import rfm_segments

class EvaluationTests(unittest.TestCase):
    def test_unknown_categories_and_missing_numeric(self):
        train=pd.DataFrame({'category':['a','b','a','b'],'amount':[1.,2.,np.nan,4.]})
        pipe=Pipeline([('preprocess',preprocessing(train)),('model',LogisticRegression())])
        pipe.fit(train,[0,1,0,1])
        before=pipe.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_.copy()
        pred=pipe.predict(pd.DataFrame({'category':['unseen'],'amount':[9999.]}))
        self.assertEqual(len(pred),1)
        np.testing.assert_array_equal(before,pipe.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_)

    def test_outcomes_and_target_proxies_are_excluded(self):
        blocked={'Days for shipping (real)','Delivery Status','Order Status','Late_delivery_risk',
            'Sales per customer','Order Item Total','Benefit per order','Order Item Discount',
            'Order Profit Per Order','Order Id','Customer Full Name','Order Item Profit Ratio'}
        for task in ['fraud','late','sales','quantity']:
            self.assertFalse(blocked & set(feature_columns(task)))
        for task in ['sales','quantity']:
            self.assertNotIn('Sales',feature_columns(task))
            self.assertNotIn('Order Item Quantity',feature_columns(task))

    def test_order_lines_never_cross_evaluation_boundaries(self):
        groups=np.repeat(np.arange(40),3)
        y=np.repeat(np.arange(40)%2,3)
        train,test=next(GroupShuffleSplit(n_splits=1,random_state=42,test_size=.2).split(y,groups=groups))
        self.assertFalse(set(groups[train])&set(groups[test]))
        for fit,validation in StratifiedGroupKFold(3,shuffle=True,random_state=42).split(y[train],y[train],groups[train]):
            self.assertFalse(set(groups[train][fit])&set(groups[train][validation]))

    def test_rfm_counts_distinct_orders_and_line_totals_once(self):
        raw=pd.DataFrame({'Order Customer Id':[1,1,2], 'Order Id':[10,10,11],
            'order date (DateOrders)':['2018-01-01','2018-01-01','2018-01-31'],
            'Order Item Total':[20.,30.,100.], 'Order Item Quantity':[2,3,5]})
        rfm=rfm_segments(raw)
        self.assertEqual(rfm.loc[1,'frequency'],1)
        self.assertEqual(rfm.loc[1,'monetary'],50.)
        self.assertEqual(rfm.loc[2,'recency'],1)
        self.assertGreater(rfm.loc[2,'recency_score'],rfm.loc[1,'recency_score'])

    def test_required_model_coverage(self):
        self.assertEqual(len(classifiers()),11) # Nine traditional + NN + baseline
        self.assertEqual(len(regressors()),9) # Seven traditional + NN + baseline

if __name__=='__main__':
    unittest.main()
